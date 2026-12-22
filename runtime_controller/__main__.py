import logging
import os

import uvicorn
from kubernetes import client, config

from .app import create_app
from .boxes import Boxes
from .config import Settings
from .k8s import KubernetesJobs
from .litellm import LiteLLMKeys


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    # httpx logs every URL at INFO.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()  # type: ignore[call-arg]
    if os.environ.get("KUBERNETES_SERVICE_HOST"):
        config.load_incluster_config()
    else:
        config.load_kube_config()
    keys = LiteLLMKeys(settings.litellm_url, settings.litellm_master_key.get_secret_value())
    boxes = Boxes(settings, KubernetesJobs(settings, client.ApiClient()), keys)
    uvicorn.run(create_app(boxes), host="0.0.0.0", port=8403, timeout_graceful_shutdown=5)


main()
