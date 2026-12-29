import os
import unittest
from unittest import mock

from config import cors_allow_origins_from_env


class CorsAllowOriginsFromEnvTest(unittest.TestCase):
    def test_defaults_to_wildcard_when_unset(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(cors_allow_origins_from_env(), ["*"])

    def test_defaults_to_wildcard_when_blank(self):
        with mock.patch.dict(os.environ, {"CORS_ALLOW_ORIGINS": "   "}, clear=True):
            self.assertEqual(cors_allow_origins_from_env(), ["*"])

    def test_parses_comma_separated_origins(self):
        value = "https://a.vercel.app, https://b.netlify.app,https://user.github.io"
        with mock.patch.dict(os.environ, {"CORS_ALLOW_ORIGINS": value}, clear=True):
            self.assertEqual(
                cors_allow_origins_from_env(),
                [
                    "https://a.vercel.app",
                    "https://b.netlify.app",
                    "https://user.github.io",
                ],
            )


if __name__ == "__main__":
    unittest.main()
