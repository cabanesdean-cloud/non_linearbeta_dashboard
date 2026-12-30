import os
import unittest

from config import cors_allow_origins_from_env


class CorsConfigTests(unittest.TestCase):
    def test_unset_env_defaults_to_wildcard(self) -> None:
        previous = os.environ.pop("CORS_ALLOW_ORIGINS", None)
        try:
            self.assertEqual(cors_allow_origins_from_env(), ["*"])
        finally:
            if previous is not None:
                os.environ["CORS_ALLOW_ORIGINS"] = previous

    def test_blank_env_defaults_to_wildcard(self) -> None:
        previous = os.environ.get("CORS_ALLOW_ORIGINS")
        os.environ["CORS_ALLOW_ORIGINS"] = "   "
        try:
            self.assertEqual(cors_allow_origins_from_env(), ["*"])
        finally:
            if previous is None:
                os.environ.pop("CORS_ALLOW_ORIGINS", None)
            else:
                os.environ["CORS_ALLOW_ORIGINS"] = previous

    def test_comma_separated_allowlist_is_parsed(self) -> None:
        previous = os.environ.get("CORS_ALLOW_ORIGINS")
        os.environ["CORS_ALLOW_ORIGINS"] = (
            "https://app.vercel.app, https://site.netlify.app, https://user.github.io"
        )
        try:
            self.assertEqual(
                cors_allow_origins_from_env(),
                [
                    "https://app.vercel.app",
                    "https://site.netlify.app",
                    "https://user.github.io",
                ],
            )
        finally:
            if previous is None:
                os.environ.pop("CORS_ALLOW_ORIGINS", None)
            else:
                os.environ["CORS_ALLOW_ORIGINS"] = previous


if __name__ == "__main__":
    unittest.main()
