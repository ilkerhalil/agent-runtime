from __future__ import annotations

from types import SimpleNamespace

from agent_runtime import k8s_operator as ko


def _cr(name="demo", generation=1, **spec):
    cr = {
        "apiVersion": f"{ko.GROUP}/{ko.VERSION}",
        "kind": ko.KIND,
        "metadata": {"name": name, "namespace": "aplat-sandbox", "uid": "uid-1", "generation": generation},
        "spec": {"agent": "claim-triage", **spec},
    }
    return cr


def test_build_pod_is_hardened_and_sidecar_only():
    pod = ko.build_pod(_cr(image="custom-runtime:1", gatewayImage="custom-gateway:2",
                           modelMode="http", modelBaseUrl="http://model:8000",
                           opsUrl="http://ops:8404", labels={"team": "claims"}))
    meta, spec = pod["metadata"], pod["spec"]
    assert meta["name"] == "demo-sandbox" and meta["namespace"] == "aplat-sandbox"
    assert meta["ownerReferences"][0]["uid"] == "uid-1" and meta["ownerReferences"][0]["controller"] is True
    assert meta["labels"]["team"] == "claims" and meta["labels"]["aplat.local/sandbox"] == "demo"
    assert spec["automountServiceAccountToken"] is False
    assert spec["securityContext"]["runAsNonRoot"] is True
    assert spec["volumes"][0] == {"name": "data", "persistentVolumeClaim": {"claimName": "demo-data"}}
    container_drop = [c for c in spec["containers"]]
    assert len(container_drop) == 2
    containers = {c["name"]: c for c in spec["containers"]}
    assert set(containers) == {"runtime", "gateway"}
    for container in containers.values():
        sc = container["securityContext"]
        assert sc["readOnlyRootFilesystem"] is True and sc["allowPrivilegeEscalation"] is False
        assert sc["capabilities"]["drop"] == ["ALL"] and sc["runAsNonRoot"] is True
        assert container["volumeMounts"] == [{"name": "data", "mountPath": "/data"}]
    assert containers["runtime"]["image"] == "custom-runtime:1"
    env = {e["name"]: e["value"] for e in containers["runtime"]["env"]}
    assert env["GATEWAY_URL"] == "http://127.0.0.1:8402" and env["OPS_URL"] == "http://ops:8404"
    genv = {e["name"]: e["value"] for e in containers["gateway"]["env"]}
    assert genv["MODEL_MODE"] == "http" and genv["MODEL_BASE_URL"] == "http://model:8000"
    assert containers["gateway"]["image"] == "custom-gateway:2"
    # no ServiceAccount token and no hostPath/hostNetwork escape hatches
    assert "hostNetwork" not in spec and "hostPath" not in str(spec["volumes"])
    # explicit ephemeral mode falls back to memory emptyDir; PVC is owner-referenced
    ephemeral = ko.build_pod(_cr(persistence={"enabled": False}))
    assert ephemeral["spec"]["volumes"][0]["emptyDir"] == {"medium": "Memory", "sizeLimit": "64Mi"}
    claim = ko.build_pvc(_cr(persistence={"enabled": True, "size": "2Gi", "storageClassName": "fast"}))
    assert claim["metadata"]["name"] == "demo-data" and claim["metadata"]["ownerReferences"][0]["uid"] == "uid-1"
    assert claim["spec"]["resources"]["requests"]["storage"] == "2Gi"
    assert claim["spec"]["storageClassName"] == "fast"


def test_network_policy_denies_egress_and_status_mapping():
    policy = ko.build_network_policy(_cr())
    assert policy["spec"]["policyTypes"] == ["Egress"]
    assert policy["spec"]["podSelector"]["matchLabels"]["aplat.local/sandbox"] == "demo"
    assert "egress" not in policy["spec"]  # deny all egress
    assert policy["metadata"]["ownerReferences"][0]["uid"] == "uid-1"
    assert ko.pod_phase(None) == "Pending"
    running = {"spec": {"containers": [{"name": "runtime"}, {"name": "gateway"}]},
               "status": {"phase": "Running", "containerStatuses": [{"ready": True}, {"ready": False}]}}
    assert ko.pod_phase(running) == "Starting"
    running["status"]["containerStatuses"][1]["ready"] = True
    assert ko.pod_phase(running) == "Ready"
    assert ko.pod_phase({"status": {"phase": "Failed"}}) == "Failed"
    assert ko._ttl_expired({"metadata": {"creationTimestamp": "2020-01-01T00:00:00Z"},
                            "spec": {"ttlSeconds": 10}}) is True
    assert ko._ttl_expired({"metadata": {"creationTimestamp": "2020-01-01T00:00:00Z"}}, ) is False


class _ApiError(Exception):
    def __init__(self, status):
        super().__init__(status)
        self.status = status


class _PodObj:
    def __init__(self, manifest):
        self.metadata = SimpleNamespace(annotations=dict(manifest["metadata"].get("annotations") or {}))
        self._manifest = manifest

    def to_dict(self):
        data = {k: v for k, v in self._manifest.items() if k != "status"}
        data["status"] = {
            "phase": "Running", "podIP": "10.0.0.7",
            "containerStatuses": [{"name": "runtime", "ready": True}, {"name": "gateway", "ready": True}],
        }
        return data


class _FakeCore:
    def __init__(self):
        self.pods = {}
        self.pvcs = {}

    def read_namespaced_persistent_volume_claim(self, name, namespace):
        if (namespace, name) not in self.pvcs:
            raise _ApiError(404)
        return SimpleNamespace(metadata=SimpleNamespace(name=name))

    def create_namespaced_persistent_volume_claim(self, namespace, body):
        self.pvcs[(namespace, body["metadata"]["name"])] = body

    def read_namespaced_pod(self, name, namespace):
        if (namespace, name) not in self.pods:
            raise _ApiError(404)
        return _PodObj(self.pods[(namespace, name)])

    def create_namespaced_pod(self, namespace, body):
        self.pods[(namespace, body["metadata"]["name"])] = body

    def delete_namespaced_pod(self, name, namespace):
        self.pods.pop((namespace, name), None)


class _FakeNetwork:
    def __init__(self):
        self.policies = {}

    def read_namespaced_network_policy(self, name, namespace):
        if (namespace, name) not in self.policies:
            raise _ApiError(404)
        return SimpleNamespace(metadata=SimpleNamespace(resource_version="1"))

    def create_namespaced_network_policy(self, namespace, body):
        self.policies[(namespace, body["metadata"]["name"])] = body

    def replace_namespaced_network_policy(self, name, namespace, body):
        self.policies[(namespace, name)] = body


class _FakeCustom:
    def __init__(self):
        self.statuses = []
        self.deleted = []

    def patch_namespaced_custom_object_status(self, group, version, namespace, plural, name, body, **kwargs):
        self.statuses.append(body["status"])

    def delete_namespaced_custom_object(self, group, version, namespace, plural, name):
        self.deleted.append(name)


def test_reconcile_creates_pod_policy_and_status_then_gc_owner():
    cr = _cr()
    core, network, custom = _FakeCore(), _FakeNetwork(), _FakeCustom()
    phase = ko.reconcile_one(custom, core, network, cr, _ApiError)
    assert phase == "Ready"
    assert ("aplat-sandbox", "demo-sandbox") in core.pods
    assert ("aplat-sandbox", "demo-egress") in network.policies
    assert ("aplat-sandbox", "demo-data") in core.pvcs
    assert custom.statuses[-1]["phase"] == "Ready" and custom.statuses[-1]["podIP"] == "10.0.0.7"
    assert custom.statuses[-1]["observedGeneration"] == 1
    # no duplicate status patch when nothing changed
    ko.reconcile_one(custom, core, network, {**cr, "status": {"phase": "Ready", "podName": "demo-sandbox",
                                                             "podIP": "10.0.0.7", "observedGeneration": 1,
                                                             "message": "Running"}}, _ApiError)
    assert len(custom.statuses) == 1
    # expired TTL deletes the CR (ownerReferences then garbage-collect pod/policy)
    expired = {**cr, "metadata": {**cr["metadata"], "creationTimestamp": "2020-01-01T00:00:00Z"},
               "spec": {**cr["spec"], "ttlSeconds": 1}}
    assert ko.reconcile_one(custom, core, network, expired, _ApiError) == "Expired"
    assert custom.deleted == ["demo"]
