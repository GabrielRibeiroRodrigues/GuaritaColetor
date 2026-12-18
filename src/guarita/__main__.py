"""`python -m guarita --config config.toml`

Sobe o vigia (guarita.vigia), que roda o coletor (guarita.collector) num processo filho e o reinicia
sozinho quando a memória enche ou quando ele cai. Para rodar o coletor direto, sem vigia (depuração):
`python -m guarita.collector --config config.toml`.
"""
from guarita.vigia import main

if __name__ == "__main__":
    raise SystemExit(main())
