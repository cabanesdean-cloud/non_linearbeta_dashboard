import os
import unittest

from config import cors_allow_origins_from_env


class CorsConfigTests(unittest.TestCase):
    def test_defaults_to_wildcard_when_unset(self) -> None:
        old = os.environ.pop("CORS_ALLOW_ORIGINS", None)
        try:
            self.assertEqual(cors_allow_origins_from_env(), ["*"])
        finally:
            if old is not None:
                os.environ["CORS_ALLOW_ORIGINS"] = old

    def test_defaults_to_wildcard_when_blank(self) -> None:
        old = os.environ.get("CORS_ALLOW_ORIGINS")
        os.environ["CORS_ALLOW_ORIGINS"] = "   "
        try:
            self.assertEqual(cors_allow_origins_from_env(), ["*"])
        finally:
            if old is None:
                os.environ.pop("CORS_ALLOW_ORIGINS", None)
            else:
                os.environ["CORS_ALLOW_ORIGINS"] = old

    def test_parses_comma_separated_origins(self) -> None:
        old = os.environ.get("CORS_ALLOW_ORIGINS")
        os.environ["CORS_ALLOW_ORIGINS"] = (
            "https://app.vercel.app, https://app.netlify.app ,https://user.github.io"
        )
        try:
            self.assertEqual(
                cors_allow_origins_from_env(),
                [
                    "https://app.vercel.app",
                    "https://app.netlify.app",
                    "https://user.github.io",
                ],
            )
        finally:
            if old is None:
                os.environ.pop("CORS_ALLOW_ORIGINS", None)
            else:
                os.environ["CORS_ALLOW_ORIGINS"] = old


if __name__ == "__main__":
    unittest.main()
