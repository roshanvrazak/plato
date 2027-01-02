"""Verify a Helm-deployed workspace can send real chat through the gateway."""

import os
import shutil

from playwright.sync_api import expect, sync_playwright


def main() -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True, executable_path=shutil.which("chromium")
        )
        try:
            page = browser.new_page()
            page.goto(os.environ["PLATO_SMOKE_URL"])
            expect(page.locator("#auth-view")).to_be_visible()
            page.fill("#passphrase-input", os.environ["PLATO_SMOKE_PASSPHRASE"])
            page.click("#login-btn")
            expect(page.locator("#workspace-view")).to_be_visible()
            page.fill("#prompt-input", "Reply with the single word ready.")
            with page.expect_response(
                lambda response: response.url.endswith("/api/chat"), timeout=180_000
            ) as chat:
                page.click("#run-chat-btn")
            response = chat.value
            if response.status != 200:
                raise RuntimeError(f"Browser chat returned HTTP {response.status}")
            body = response.json()
            assert body["content"].strip()
            expect(page.locator("#chat-result .result-output")).to_contain_text(
                body["content"].strip()
            )
            print(f"Browser sign-in and live chat passed through Helm: {body['model']}")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
