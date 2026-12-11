"""CLI: recommend | collect | train | telemetry | serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import build_rows, load_reports_file, load_rows_jsonl, save_rows_jsonl
from .hardware import HardwareProfile, detect_hardware
from .model import PerformanceModel
from .protondb import GameSummary, ProtonDBClient
from .recommend import format_recommendation, recommend
from .telemetry import parse_mangohud_log, sample_loop, summarize_samples


def _load_hardware(path: str | None) -> HardwareProfile:
    if path:
        return HardwareProfile.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    return detect_hardware()


def _load_summary_offline(path: str, appid: int) -> GameSummary:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return GameSummary.from_api(data, appid=appid)


def _load_model(path: str | None) -> PerformanceModel:
    if path and Path(path).exists():
        return PerformanceModel.load(path)
    return PerformanceModel()


def cmd_recommend(args) -> int:
    profile = _load_hardware(args.hardware)
    if args.offline_summary:
        summary: GameSummary | None = _load_summary_offline(args.offline_summary, args.appid)
    else:
        summary = ProtonDBClient().get_summary(args.appid)
        if summary is None:
            print(f"Aviso: sem sumário no ProtonDB para appid {args.appid} "
                  "(0 relatos ou rede indisponível); predição só pelo hardware.",
                  file=sys.stderr)
    model = _load_model(args.model)
    prediction = model.predict(profile, summary)
    summary_obj = summary
    if summary_obj is not None:
        summary_obj.appid = args.appid
    rec = recommend(profile, summary_obj, prediction)
    if args.json:
        print(json.dumps({
            "appid": args.appid,
            "name": args.name,
            "hardware": profile.to_dict(),
            "summary": summary.to_dict() if summary else None,
            "prediction": prediction.to_dict(),
            "recommendation": rec.to_dict(),
        }, ensure_ascii=False, indent=2))
    else:
        print(format_recommendation(rec, name=args.name))
        for explanation in prediction.explanations:
            print(f"  · {explanation}")
    return 0


def cmd_collect(args) -> int:
    client = ProtonDBClient()
    summaries = {}
    for appid in args.appid:
        summary = client.get_summary(appid)
        summaries[appid] = summary.to_dict() if summary else None
        if summary:
            print(f"{appid}: tier={summary.effective_tier} score={summary.score} "
                  f"confidence={summary.confidence} total={summary.total}")
        else:
            print(f"{appid}: sem relatórios no ProtonDB (404)")

    rows = []
    if args.reports_file:
        reports = load_reports_file(args.reports_file)
        rows = build_rows(reports)
        print(f"Relatórios normalizados: {len([r for r in reports if r])} válidos "
              f"de {len(reports)}; linhas deduplicadas: {len(rows)}")
    else:
        print("Aviso: endpoint de relatórios individuais do ProtonDB mudou (404). "
              "Use --reports-file com um dump/JSON público de relatórios para treinar; "
              "os sumários acima já alimentam a recomendação.", file=sys.stderr)

    if args.out:
        save_rows_jsonl(rows, args.out)
        print(f"Linhas salvas em {args.out}")
    return 0


def cmd_train(args) -> int:
    rows = load_rows_jsonl(args.data)
    model = PerformanceModel()
    metrics = model.train(rows)
    model.save(args.out)
    if args.json:
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
    else:
        print(f"Treino concluído: backend={model.backend} linhas={metrics.get('n_train')}")
        for key, value in metrics.items():
            print(f"  - {key}: {value}")
        print(f"Modelo salvo em {args.out}")
    return 0


def cmd_telemetry(args) -> int:
    if args.mangohud_log:
        text = Path(args.mangohud_log).read_text(encoding="utf-8", errors="replace")
        summary = summarize_samples(parse_mangohud_log(text))
    else:
        samples = sample_loop(duration_s=args.duration, interval_s=args.interval)
        summary = summarize_samples(samples)
        if args.out:
            Path(args.out).write_text(
                json.dumps([s.to_dict() for s in samples], ensure_ascii=False, indent=2),
                encoding="utf-8")
            print(f"{len(samples)} amostras salvas em {args.out}", file=sys.stderr)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print("Telemetria:")
        for key, value in summary.items():
            print(f"  - {key}: {value}")
    return 0


def cmd_serve(args) -> int:
    try:
        import uvicorn
        from .api import create_app
    except ImportError:
        print("Erro: instale as dependências da API com: pip install '.[api]'", file=sys.stderr)
        return 2
    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="linux-game-perf",
        description="Prevê desempenho/compatibilidade de jogos no Linux e sugere ajustes antes de abrir o jogo.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("recommend", help="recomenda Proton/config para um jogo (appid Steam)")
    p.add_argument("--appid", type=int, required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--offline-summary", default=None, help="JSON de sumário do ProtonDB (sem rede)")
    p.add_argument("--hardware", default=None, help="JSON de hardware; padrão: detectar a máquina")
    p.add_argument("--model", default=None, help="modelo treinado (model.json)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_recommend)

    p = sub.add_parser("collect", help="busca sumários no ProtonDB e normaliza relatórios de arquivo")
    p.add_argument("--appid", type=int, action="append", required=True)
    p.add_argument("--reports-file", default=None)
    p.add_argument("--out", default=None, help="saída JSONL de linhas de treino")
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("train", help="treina o modelo a partir de linhas JSONL")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("telemetry", help="resume telemetria ao vivo ou log CSV do MangoHud")
    p.add_argument("--mangohud-log", default=None)
    p.add_argument("--duration", type=float, default=5.0)
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--out", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_telemetry)

    p = sub.add_parser("serve", help="sobe a API FastAPI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
