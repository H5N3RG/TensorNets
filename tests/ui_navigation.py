"""Use the same visible compatibility entry points as a panel operator."""

def open_compatibility_tool(page, target):
    page.locator("nav [data-page=settings]").click()
    if target in ("training", "posttraining"):
        details = page.locator("#classic-training-tools")
        if not details.evaluate("(element) => element.open"):
            details.locator("summary").click()
    page.locator(f'#workspace-tools-card [data-page="{target}"]').click()
