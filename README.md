# agent-runtime

Bir çalışma = mesajlar → gateway model → gateway araç → model döngüsü.

- `POST /v1/runs`, `GET /v1/runs/{trace_id}`, `POST /v1/runs/{trace_id}/cancel`.
- Onay: araç izin gerektirirse çalışma `onay_bekliyor` olur; durum `run.state_json`'a kaydedilir, beklemede model/araç çağrılmaz. `POST /v1/runs/{trace_id}/resume` `{approval_id}` bekleyen çağrıyı tek kullanımlık onayla sürdürür.
- Dış çağrılar yalnız `GATEWAY_URL` (varsayılan `:8402`); trace `OPS_URL` (`:8404`) adresine en iyi çaba ile gider, izleme arızası çalışmayı durdurmaz.
- Durdurma bayrağı her adımda kontrol edilir; onay gereken araç çağrısı `onay_bekliyor` ile duraklar. Model çağrısı sürerken gelen iptal, çağrı dönüp sonuç işlenmeden önce durdurur; araç çağrılmaz (mid-flight test).
- Kalıcılık: `RUNTIME_DB` (SQLite). Model adaptörü stub (`MODEL_MODE` gateway'de).
- İzleme: span'lar `gen_ai.*` alanlarıyla `OPS_URL`'e gider; `OTEL_EXPORTER_OTLP_ENDPOINT` varsa aynı span'lar OTLP/HTTP JSON olarak da yollanır.
- Sınır: `run_local.py` süreç sınırıdır; gerçek izolasyon `scripts/sandbox_demo.py` ile Docker `--internal` ağında read-only, non-root, cap-drop ALL konteynerdir (dış çıkış kapalı). Runtime içinde araç uygulayıcısı yoktur.
- Kubernetes operatörü: `agent_runtime.k8s_operator` (`k8s/crd.yaml`, `k8s/rbac.yaml`, `k8s/operator.yaml`) `AgentSandbox` CR'ını read-only rootfs, non-root, cap-drop ALL, token'sız Pod (runtime+gateway sidecar) ve deny-all-egress `NetworkPolicy`'ye çevirir; ownerReferences ile CR silinince GC; `ttlSeconds`; generation değişince Pod yeniden yaratılır. `scripts/k8s_demo.py` kind üzerinde `K8S_OK` üretir. Ayrıntı: `k8s/README.md`.
- Test: `.venv/bin/pytest agent-runtime/tests -q`.
