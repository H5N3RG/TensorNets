"""Use the same visible compatibility entry points as a panel operator."""

def open_compatibility_tool(page, target):
    if target=="inference":
        page.locator("nav [data-page=inference]").click()
        return
    page.locator("nav [data-page=settings]").click()
    workspace=page.locator("[data-settings-view=workspace]")
    if workspace.count():
        workspace.click()
    if target in ("training", "posttraining"):
        details = page.locator("#classic-training-tools")
        if not details.evaluate("(element) => element.open"):
            details.locator("summary").click()
    page.locator(f'#workspace-tools-card [data-page="{target}"]').click()
