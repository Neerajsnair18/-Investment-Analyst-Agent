"""
IBM Granite (watsonx.ai) client wrapper.

Provides a thin, reusable interface around the ibm-watsonx-ai SDK so that
every pipeline task can call Granite without boilerplate.
"""

from __future__ import annotations

import os
import logging
from typing import Any

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
#  Lazy import – ibm-watsonx-ai may not be installed in every environment.    #
# --------------------------------------------------------------------------- #
try:
    from ibm_watsonx_ai import APIClient, Credentials
    from ibm_watsonx_ai.foundation_models import ModelInference
    from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

    _SDK_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SDK_AVAILABLE = False
    logger.warning(
        "ibm-watsonx-ai SDK not found. Install it with: pip install ibm-watsonx-ai"
    )


class GraniteClient:
    """
    Thin wrapper around IBM Granite via watsonx.ai.

    Usage
    -----
    client = GraniteClient()
    response = client.generate("Summarise the following earnings report: ...")
    """

    DEFAULT_PARAMS: dict[str, Any] = {
        "max_new_tokens": 1024,
        "min_new_tokens": 10,
        "temperature": 0.2,
        "top_p": 0.9,
        "repetition_penalty": 1.05,
    }

    def __init__(
        self,
        model_id: str | None = None,
        project_id: str | None = None,
        url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model_id = model_id or os.getenv("IBM_MODEL_ID", "ibm/granite-13b-chat-v2")
        self.project_id = project_id or os.getenv("IBM_PROJECT_ID", "")
        self.url = url or os.getenv("IBM_WATSON_URL", "https://us-south.ml.cloud.ibm.com")
        self.api_key = api_key or os.getenv("IBM_API_KEY", "")

        self._model: Any = None
        self._initialised = False

    # ------------------------------------------------------------------ #
    #  Initialisation                                                      #
    # ------------------------------------------------------------------ #

    def _init_model(self) -> None:
        """Lazily initialise the Granite model client."""
        if self._initialised:
            return

        if not _SDK_AVAILABLE:
            raise RuntimeError(
                "ibm-watsonx-ai SDK is required. Install: pip install ibm-watsonx-ai"
            )
        if not self.api_key:
            raise ValueError("IBM_API_KEY environment variable is not set.")
        if not self.project_id:
            raise ValueError("IBM_PROJECT_ID environment variable is not set.")

        credentials = Credentials(url=self.url, api_key=self.api_key)
        self._model = ModelInference(
            model_id=self.model_id,
            credentials=credentials,
            project_id=self.project_id,
            params=self.DEFAULT_PARAMS,
        )
        self._initialised = True
        logger.info("GraniteClient initialised with model: %s", self.model_id)

    # ------------------------------------------------------------------ #
    #  Core generation method                                              #
    # ------------------------------------------------------------------ #

    def generate(
        self,
        prompt: str,
        params: dict[str, Any] | None = None,
    ) -> str:
        """
        Generate text from the Granite model.

        Parameters
        ----------
        prompt : str
            The input prompt to send to the model.
        params : dict, optional
            Override generation parameters for this call.

        Returns
        -------
        str
            Generated text from the model.
        """
        self._init_model()

        effective_params = {**self.DEFAULT_PARAMS, **(params or {})}
        self._model.params = effective_params

        logger.debug("Sending prompt to Granite (length=%d chars)", len(prompt))
        response = self._model.generate_text(prompt=prompt)
        logger.debug("Received response (length=%d chars)", len(response))

        return response.strip()

    def chat(self, system_prompt: str, user_message: str) -> str:
        """
        Convenience wrapper that formats a system + user turn before calling generate().

        Parameters
        ----------
        system_prompt : str
            System-level instruction for the model.
        user_message : str
            The user turn content.

        Returns
        -------
        str
            Model-generated reply.
        """
        formatted = (
            f"<|system|>\n{system_prompt}\n"
            f"<|user|>\n{user_message}\n"
            f"<|assistant|>\n"
        )
        return self.generate(formatted)


# Singleton instance shared across pipeline tasks
_default_client: GraniteClient | None = None


def get_granite_client() -> GraniteClient:
    """Return the shared GraniteClient singleton."""
    global _default_client
    if _default_client is None:
        _default_client = GraniteClient()
    return _default_client
