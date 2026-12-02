from __future__ import annotations

import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from google.protobuf import descriptor_pb2
from pydantic import ValidationError

from translator_sidecar import provider_contract


ROOT = Path(__file__).resolve().parents[1]


class Task1BoundaryTests(unittest.TestCase):
    def test_protobuf_descriptor_declares_service_and_contract_messages(self) -> None:
        proto_root = ROOT / "proto"
        proto_path = proto_root / "translator/provider/v1/provider.proto"

        with tempfile.TemporaryDirectory() as temporary_directory:
            descriptor_path = Path(temporary_directory) / "provider.pb"
            subprocess.run(
                [
                    "protoc",
                    f"--proto_path={proto_root}",
                    f"--descriptor_set_out={descriptor_path}",
                    "--include_imports",
                    str(proto_path.relative_to(proto_root)),
                ],
                cwd=proto_root,
                check=True,
                capture_output=True,
                text=True,
            )
            file_set = descriptor_pb2.FileDescriptorSet.FromString(descriptor_path.read_bytes())

        provider_file = next(
            (f for f in file_set.file if f.name == "translator/provider/v1/provider.proto"),
            None,
        )
        self.assertIsNotNone(provider_file)
        assert provider_file is not None

        services = {svc.name: {m.name: m for m in svc.method} for svc in provider_file.service}
        self.assertIn("ProviderTransport", services)
        transport = services["ProviderTransport"]

        stream_method = transport["Stream"]
        self.assertTrue(stream_method.client_streaming)
        self.assertTrue(stream_method.server_streaming)
        self.assertEqual(stream_method.input_type, ".translator.provider.v1.ProviderRequest")
        self.assertEqual(stream_method.output_type, ".translator.provider.v1.ProviderEvent")

        probe_method = transport["Probe"]
        self.assertFalse(probe_method.client_streaming)
        self.assertFalse(probe_method.server_streaming)
        self.assertEqual(probe_method.input_type, ".translator.provider.v1.ProviderProbeRequest")
        self.assertEqual(probe_method.output_type, ".translator.provider.v1.ProviderProbeResponse")

        messages = {msg.name: msg for msg in provider_file.message_type}
        enums = {en.name: {v.name: v.number for v in en.value} for en in provider_file.enum_type}

        for legacy_msg in ("VoiceProfile", "TranslationMode", "LatencyPolicyState"):
            self.assertNotIn(legacy_msg, messages)
            self.assertNotIn(legacy_msg, enums)

        self.assertEqual(set(enums["AudioDirection"].keys()), {
            "AUDIO_DIRECTION_UNSPECIFIED",
            "AUDIO_DIRECTION_MICROPHONE",
            "AUDIO_DIRECTION_SPEAKER",
        })
        self.assertEqual(set(enums["ProviderId"].keys()), {
            "PROVIDER_ID_UNSPECIFIED",
            "PROVIDER_ID_GEMINI",
        })
        self.assertEqual(set(enums["ModelKind"].keys()), {
            "MODEL_KIND_UNSPECIFIED",
            "MODEL_KIND_SPEECH_TO_SPEECH",
        })
        self.assertEqual(set(enums["ComputeDevice"].keys()), {
            "COMPUTE_DEVICE_UNSPECIFIED",
            "COMPUTE_DEVICE_CLOUD",
        })

        request_oneof_fields = {
            field.name for field in messages["ProviderRequest"].field if field.HasField("oneof_index")
        }
        self.assertEqual(
            request_oneof_fields,
            {
                "open_session",
                "input_frame",
                "cancel_utterance",
                "close_session",
                "update_debug_text",
            },
        )
        event_oneof_fields = {
            field.name for field in messages["ProviderEvent"].field if field.HasField("oneof_index")
        }
        self.assertEqual(
            event_oneof_fields,
            {
                "session_opened",
                "audio_delta",
                "transcript_delta",
                "translation_delta",
                "utterance_final",
                "session_closed",
                "health",
                "latency",
                "error",
            },
        )

        open_fields = {f.name: f for f in messages["OpenProviderSession"].field}
        for name in ("target_language_code", "echo_target_language", "model_id"):
            self.assertIn(name, open_fields)

        opened_fields = {f.name: f for f in messages["ProviderSessionOpened"].field}
        self.assertIn("event_sequence", opened_fields)
        self.assertEqual(opened_fields["event_sequence"].number, 7)
        self.assertEqual(
            opened_fields["event_sequence"].type,
            descriptor_pb2.FieldDescriptorProto.TYPE_UINT64,
        )

        self.assertEqual(
            set(enums["CloseRequestReason"].keys()),
            {
                "CLOSE_REQUEST_REASON_UNSPECIFIED",
                "CLOSE_REQUEST_REASON_USER_STOP",
                "CLOSE_REQUEST_REASON_ROUTE_REMOVED",
                "CLOSE_REQUEST_REASON_DEVICE_UNAVAILABLE",
                "CLOSE_REQUEST_REASON_PROVIDER_SWITCH",
                "CLOSE_REQUEST_REASON_DAEMON_SHUTDOWN",
            },
        )
        self.assertIn("SESSION_CLOSE_REASON_PROVIDER_FAILURE", enums["SessionCloseReason"])
        self.assertIn("SESSION_CLOSE_REASON_CLOSE_TIMEOUT", enums["SessionCloseReason"])

    def test_python_pydantic_contracts_validate_schemas_models_and_languages(self) -> None:
        fixture = json.loads((ROOT / "tests/contract-fixtures/open_session.json").read_text())
        opened = provider_contract.OpenProviderSession.model_validate(fixture)
        self.assertEqual(opened.schema_version, "translator.provider.open_session.v1")
        self.assertEqual(opened.provider_id, provider_contract.ProviderId.GEMINI)
        self.assertEqual(opened.model_id, "gemini-3.5-live-translate-preview")
        self.assertEqual(opened.direction_id, provider_contract.AudioDirection.MICROPHONE)
        self.assertEqual(opened.target_language_code, "en")

        self.assertIn("pt-BR", provider_contract.SUPPORTED_TARGET_LANGUAGE_CODES)
        self.assertIn("zh-Hans", provider_contract.SUPPORTED_TARGET_LANGUAGE_CODES)
        for bad_code in ("pt", "zh", "zz"):
            bad = {**fixture, "target_language_code": bad_code}
            with self.assertRaises(ValidationError):
                provider_contract.OpenProviderSession.model_validate(bad)

        bad_model = {**fixture, "model_id": "gemini-other-model"}
        with self.assertRaises(ValidationError):
            provider_contract.OpenProviderSession.model_validate(bad_model)

        self.assertEqual(provider_contract.ProviderProbeRequest().schema_version, "translator.provider.probe_request.v1")
        self.assertEqual(provider_contract.CloseProviderSession(
            session_id=uuid4(),
            reason=provider_contract.CloseRequestReason.USER_STOP,
        ).schema_version, "translator.provider.close_session.v1")

    def test_frontend_sources_do_not_define_or_transport_raw_pcm(self) -> None:
        source_root = ROOT / "apps/translator-ui/src"
        forbidden = re.compile(
            r"\b(?:Uint8Array|ArrayBuffer|ProviderInputFrame|ProviderAudioDelta"
            r"|raw_pcm|pcm_bytes)\b"
        )
        violations: list[str] = []
        checked_files = 0

        self.assertTrue(source_root.is_dir(), "frontend source root must exist")

        for path in source_root.rglob("*"):
            if path.suffix not in {".ts", ".tsx", ".js", ".jsx"}:
                continue
            checked_files += 1
            match = forbidden.search(path.read_text())
            if match:
                violations.append(f"{path.relative_to(ROOT)}:{match.group(0)}")

        self.assertGreater(checked_files, 0, "at least one frontend source must be checked")
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
