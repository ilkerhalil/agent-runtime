# agent-runtime (stage 1)

Bir çalışma = mesajlar → gateway model → gateway araç → model döngüsü.

- `POST /v1/runs`, `GET /v1/runs/{trace_id}`, `POST /v1/runs/{trace_id}/cancel`.
- Onay: araç izin gerektirirse çalışma `onay_bekliyor` olur; durum `run.state_json`'a kaydedilir, beklemede model/araç çağrılmaz. `POST /v1/runs/{trace_id}/resume` `{approval_id}` bekleyen çağrıyı tek kullanımlık onayla sürdürür.
- Dış çağrılar yalnız `GATEWAY_URL` (varsayılan `:8402`); trace `OPS_URL` (`:8404`) adresine en iyi çaba ile gider, izleme arızası çalışmayı durdurmaz.
- Durdurma bayrağı her adımda kontrol edilir; onay gereken araç çağrısı `onay_bekliyor` ile duraklar.
- Kalıcılık: `RUNTIME_DB` (SQLite). Model adaptörü stub (`MODEL_MODE` gateway'de).
- Sınır: bu yerel sürüm süreç sınırıdır; gerçek ağ/kutu izolasyonu (Kubernetes Agent Sandbox, iç ağ yalnız gateway) sonraki adımdır. Runtime içinde araç uygulayıcısı yoktur.
- Test: `.venv/bin/pytest agent-runtime/tests -q`.
