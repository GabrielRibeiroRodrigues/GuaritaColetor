"""Mostra o que está guardado na fila local (data/outbox.sqlite), só leitura.

  python tools/ver_fila.py                 # resumo + últimas 30 leituras
  python tools/ver_fila.py -n 100          # últimas 100
  python tools/ver_fila.py --csv saida.csv # exporta tudo para CSV (abre no Excel)

Status: pending = esperando envio (ex.: sem internet), delivered = já está no painel,
failed = recusada pela API (não será reenviada). As fotos são apagadas da fila depois de entregues,
e as leituras entregues são removidas depois de 24 h (outbox.delivered_ttl_h).
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "data" / "outbox.sqlite"


def hora(ts):
    return datetime.fromtimestamp(ts).strftime("%d/%m %H:%M:%S") if ts else "-"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=30, help="quantas leituras mostrar (padrão 30)")
    ap.add_argument("--csv", help="exporta todas as linhas para este arquivo CSV")
    args = ap.parse_args()

    if not DB.exists():
        print(f"Fila não encontrada: {DB}")
        return 1
    # Só leitura: não bloqueia nem altera a fila que o coletor está usando.
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    cols = ("id, plate, confidence, ts, direction, camera_id, status, attempts, last_error, "
            "delivered_at, processing_ms, image IS NOT NULL")

    if args.csv:
        rows = db.execute(f"SELECT {cols} FROM outbox ORDER BY id").fetchall()
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["id", "placa", "confianca_%", "passou", "direcao", "camera", "status", "tentativas",
                        "ultimo_erro", "enviada", "ocr_ms", "tem_foto"])
            for r in rows:
                w.writerow([r[0], r[1], f"{r[2] * 100:.0f}", hora(r[3]), r[4], r[5], r[6], r[7], r[8] or "",
                            hora(r[9]), r[10], "sim" if r[11] else "não"])
        print(f"{len(rows)} linhas exportadas para {args.csv}")
        return 0

    contagem = dict(db.execute("SELECT status, count(*) FROM outbox GROUP BY status").fetchall())
    print(f"Fila local: {DB}")
    print(f"  esperando envio (pending): {contagem.get('pending', 0)}   "
          f"enviadas (delivered): {contagem.get('delivered', 0)}   "
          f"recusadas (failed): {contagem.get('failed', 0)}")
    print()
    rows = db.execute(f"SELECT {cols} FROM outbox ORDER BY id DESC LIMIT ?", (args.n,)).fetchall()
    if not rows:
        print("(nenhuma leitura guardada)")
        return 0
    print(f"{'passou':<15} {'placa':<8} {'conf':>5}  {'status':<10} {'enviada':<15} {'tent.':>5}  erro")
    print("-" * 80)
    for r in rows:
        print(f"{hora(r[3]):<15} {r[1]:<8} {r[2] * 100:>4.0f}%  {r[6]:<10} {hora(r[9]):<15} {r[7]:>5}  "
              f"{(r[8] or '')[:40]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
