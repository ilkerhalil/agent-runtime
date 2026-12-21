# agent-runtime

Bir çalışma = mesajlar → gateway model → gateway araç → model döngüsü.

- `POST /v1/runs`, `GET /v1/runs/{trace_id}`, `POST /v1/runs/{trace_id}/cancel`.
- Onay: araç izin gerektirirse çalışma `onay_bekliyor` olur; durum `run.state_json`'a kaydedilir, beklemede model/araç çağrılmaz. `POST /v1/runs/{trace_id}/resume` `{approval_id}` bekleyen çağrıyı tek kullanımlık onayla sürdürür.
- Dış çağrılar yalnız `GATEWAY_URL` (varsayılan `:8402`); trace `OPS_URL` (`:8404`) adresine en iyi çaba ile gider, izleme arızası çalışmayı durdurmaz.
- Durdurma bayrağı her adımda kontrol edilir; onay gereken araç çağrısı `onay_bekliyor` ile duraklar. Model çağrısı sürerken gelen iptal, çağrı dönüp sonuç işlenmeden önce durdurur; araç çağrılmaz (mid-flight test).
- Kalıcılık: `RUNTIME_DB` (SQLite). Model adaptörü stub (`MODEL_MODE` gateway'de).
- İzleme: span'lar `gen_ai.*` alanlarıyla `OPS_URL`'e gider; `OTEL_EXPORTER_OTLP_ENDPOINT` varsa aynı span'lar OTLP/HTTP JSON olarak da yollanır.
- Bellek/oturum: `session` tablosu `(session_id, agent)` başına yalnız kullanıcı/asistan son metin turlarını saklar (sistem prompt'u, araç çağrıları ve ham araç payload'ları yazılmaz; son 20 mesaj). `POST /v1/runs` içindeki `session_id` ile önceki turlar modele eklenir; `memory` tablosundaki anahtar-değer bilgiler sistem prompt'una `## Session memory` olarak enjekte edilir. API: `GET/DELETE /v1/sessions/{id}`, `GET /v1/sessions/{id}/messages?agent=`, `GET/PUT /v1/sessions/{id}/memory`, `DELETE /v1/sessions/{id}/memory/{key}?agent=`. Onay duraklamasında `session_id` run state'inde taşınır, resume sonunda kaydedilir.
- Sınır: `run_local.py` süreç sınırıdır; gerçek izolasyon `scripts/sandbox_demo.py` ile Docker `--internal` ağında read-only, non-root, cap-drop ALL konteynerdir (dış çıkış kapalı). Runtime içinde araç uygulayıcısı yoktur.
- Kubernetes operatörü: `agent_runtime.k8s_operator` (`k8s/crd.yaml`, `k8s/rbac.yaml`, `k8s/operator.yaml`) `AgentSandbox` CR'ını read-only rootfs, non-root, cap-drop ALL, token'sız Pod (runtime+gateway sidecar) ve deny-all-egress `NetworkPolicy`'ye çevirir; ownerReferences ile CR silinince GC; `ttlSeconds`; generation değişince Pod yeniden yaratılır. Oturum/bellek kalıcılığı için `/data` varsayılan olarak `persistence` PVC'sine bağlanır (`size`, `storageClassName`); `persistence.enabled: false` bellek `emptyDir`'e döner. `scripts/k8s_demo.py` kind üzerinde Pod yeniden yaratıldıktan sonra oturumun korunduğunu doğrular. Ayrıntı: `k8s/README.md`.
- Paketleme: `kubernetes` istemcisi yalnız operatör içindir (`pip install -e '.[k8s]'` veya `k8s/Dockerfile`); runtime servisi bu bağımlılık olmadan çalışır.
- Test: `.venv/bin/pytest agent-runtime/tests -q` (9 test: run loop/onay/cancel, oturum-bellek, K8s operatör).
