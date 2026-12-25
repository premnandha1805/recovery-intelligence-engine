"""Optional built-app smoke test. Use Python Playwright and Chromium, with no live calls."""
from pathlib import Path
from shutil import which

from playwright.sync_api import sync_playwright


def main():
    dist = Path(__file__).resolve().parent / "dist"
    calls = []

    def serve(route):
        request = route.request
        if request.method == "OPTIONS":
            route.fulfill(status=204, headers={"Access-Control-Allow-Origin":"*",
                          "Access-Control-Allow-Headers":"content-type"})
        elif request.url.endswith("/decisions"):
            data = request.post_data_json
            calls.append(data)
            route.fulfill(json=dict(payment_id=data["payment_id"], final_action="WAIT",
                                    decision_source="test", request_id="synthetic",
                                    confidence=None, reasoning="Pending verification"),
                          headers={"Access-Control-Allow-Origin":"*"})
        elif request.url.endswith("/health"):
            route.fulfill(json={"status":"ok"}, headers={"Access-Control-Allow-Origin":"*"})
        elif request.url.startswith("https://study.invalid/"):
            name = request.url.removeprefix("https://study.invalid/") or "index.html"
            route.fulfill(path=dist / name)
        else:
            route.abort()

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=which("chromium"))
        for width in (390, 768, 1440):
            page = browser.new_page(viewport=dict(width=width, height=920))
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.route("**/*", serve)
            page.goto("https://study.invalid/")
            page.get_by_text("Awaiting evaluation").wait_for()
            page.get_by_label("Payment status").select_option("pending")
            page.get_by_text("Evaluate Payment").click()
            page.get_by_text("FINAL ACTION: WAIT").wait_for()
            assert calls[-1]["features"]["contact_consent"] is False
            assert calls[-1]["features"]["status"] == "pending"
            page.locator("nav button").nth(1).click()
            page.get_by_text("When is history worth fetching?").wait_for()
            for item in ("No reminders", "60-day lag", "20% outage", "One reminder"):
                page.get_by_text(item, exact=True).click()
                assert page.locator("tbody tr").count() == 9
                assert page.evaluate("document.documentElement.scrollWidth") <= width
            page.get_by_label("Policy contrast").select_option("adaptive-commit")
            page.get_by_label("Burden metric").select_option("nudges")
            page.get_by_text("Historical attempt comparison", exact=True).click()
            page.get_by_text("Return to invoice study").click()
            page.locator("nav button").nth(2).click()
            page.locator("nav button").first.click()
            assert page.get_by_label("Payment status").input_value() == "pending"
            assert not errors, errors
            print("Passed", width)
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
