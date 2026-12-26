"""XSS-safe Markdown rendering for assistant messages in the Agent Chat and Inference Playground."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "assets" / "app.js"

GERMAN_SAMPLE = """Auf dem Laptop würde ich **ein Sprachmodell mit etwa 4–6 Mio. Parametern von Grund auf trainieren**. Das ist meine praktische Oberkante für einen ersten ernsthaften Lauf, kein hartes Hardwarelimit. TensorNets sieht einen **i5‑1035G4, 7,5 GB RAM und nur ein CPU-Backend**. Entscheidend ist hier, wie viele Tokens du in vertretbarer Zeit trainieren kannst – nicht bloß, wie groß das Modell sein darf, damit es noch in den RAM passt.

| Ziel | Was ich nehmen würde |
|---|---|
| Pipeline testen | `modern-tiny` unverändert mit dem mitgelieferten Korpus |
| Bestes lokales Experiment | `modern-tiny` als Basis: `d_model=256`, 4 Layer, Kontext 128, BPE mit 2–4k Vokabular, FP32 und Microbatch 4–8. Erst den Trunk messen, dann die Experten trainieren. |
| Bewusst ans Limit gehen | Das aktive `desktop-gpu`-Modell mit **12,2 Mio. Parametern** nur mit deutlich kleinerem Batch als den eingestellten 32 testen. Es könnte in den RAM passen, aber ich würde dafür erst nach einem Benchmark einen langen Lauf einplanen. |

Für den eigentlichen Lauf würde ich einen **sauberen Korpus aus einer engen Domäne** nehmen und zunächst **5–20 Mio. verarbeitete Tokens** anpeilen, sofern der Benchmark zeitlich passt.

**Aktuell ist nichts startbereit:** Beim aktiven Preset fehlt der Korpus, und `expert1` sowie `expert2` sind nicht zugewiesen."""

NODE_SCRIPT = r"""
const fs = require('fs');
const src = fs.readFileSync(process.argv[1], 'utf8');
const start = src.indexOf('/* markdown-renderer-start */');
const end = src.indexOf('/* markdown-renderer-end */');
if (start < 0 || end < 0) { console.error('renderer markers missing'); process.exit(2); }
eval(src.slice(start, end));
const inputs = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = {};
for (const [k, v] of Object.entries(inputs)) out[k] = renderMarkdown(v);
process.stdout.write(JSON.stringify(out));
"""


def render_all(cases):
    node = shutil.which("node")
    if not node:
        raise unittest.SkipTest("node is not available")
    proc = subprocess.run(
        [node, "-e", NODE_SCRIPT, str(APP_JS)],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise AssertionError(proc.stderr)
    return json.loads(proc.stdout)


class MarkdownChatTests(unittest.TestCase):
    def test_german_sample_renders_bold_code_and_table(self):
        html = render_all({"sample": GERMAN_SAMPLE})["sample"]
        self.assertIn("<strong>ein Sprachmodell mit etwa 4–6 Mio. Parametern von Grund auf trainieren</strong>", html)
        self.assertIn('<code class="md-code">modern-tiny</code>', html)
        self.assertIn('<code class="md-code">d_model=256</code>', html)
        self.assertIn("<table", html)
        self.assertIn("<thead>", html)
        self.assertIn("<tbody>", html)
        self.assertIn("<th>Ziel</th>", html)
        self.assertIn("<th>Was ich nehmen würde</th>", html)
        self.assertEqual(html.count("<tr>"), 4)  # header plus three body rows
        self.assertIn("<strong>12,2 Mio. Parametern</strong>", html)
        self.assertNotIn("**", html)
        self.assertNotIn("|---", html)

    def test_blocks_lists_and_https_links(self):
        md = (
            "# Heading\n\n"
            "```python\nprint('**x**')\n<script>bad()</script>\n```\n\n"
            "- alpha\n- beta **bold**\n\n"
            "1. one\n2. two\n\n"
            "> quoted *text*\n\n"
            "---\n\n"
            "See [docs](https://example.com/docs?a=1&b=2) and *italic*."
        )
        html = render_all({"md": md})["md"]
        self.assertIn('<h3 class="md-h">Heading</h3>', html)
        self.assertIn('<pre class="md-pre"><code class="language-python">', html)
        self.assertIn("print(&#39;**x**&#39;)", html)
        self.assertIn("&#60;script&#62;bad()&#60;/script&#62;", html)
        self.assertNotIn("<script", html)
        self.assertIn("<ul class=\"md-list\"><li>alpha</li><li>beta <strong>bold</strong></li></ul>", html)
        self.assertIn("<ol class=\"md-list\"><li>one</li><li>two</li></ol>", html)
        self.assertIn("<blockquote", html)
        self.assertIn("<em>text</em>", html)
        self.assertIn("<hr", html)
        self.assertIn(
            '<a href="https://example.com/docs?a=1&#38;b=2" target="_blank" rel="noopener noreferrer">docs</a>',
            html,
        )
        self.assertIn("<em>italic</em>", html)

    def test_xss_payloads_are_inert(self):
        payloads = {
            "script": "<script>alert(1)</script>",
            "img": "<img src=x onerror=alert(1)>",
            "svg": "<svg onload=alert(1)>",
            "js_link": "[click](javascript:alert(1))",
            "js_link_case": "[click](JaVaScRiPt:alert(1))",
            "js_link_space": "[click]( javascript:alert(1))",
            "data_link": "[click](data:text/html,<script>alert(1)</script>)",
            "vb_link": "[click](vbscript:msgbox(1))",
            "attr_break": '[x](https://example.com/" onmouseover="alert(1))',
            "code_html": "`<img src=x onerror=alert(1)>`",
            "fence_html": "```\n<img src=x onerror=alert(1)>\n```",
            "table_html": "| a | b |\n|---|---|\n| <script>alert(1)</script> | <img src=x onerror=alert(1)> |",
        }
        out = render_all(payloads)
        for name, html in out.items():
            with self.subTest(payload=name):
                low = html.lower()
                self.assertNotIn("<script", low)
                self.assertNotIn("<img", low)
                self.assertNotIn("<svg", low)
                self.assertNotIn("onerror=", low)
                self.assertNotIn("onload=", low)
                self.assertNotIn("javascript:", low)
                self.assertNotIn("vbscript:", low)
                self.assertNotIn('href="data:', low)
                self.assertNotIn("onmouseover=\"", low)
        self.assertIn("click", out["js_link"])
        self.assertNotIn("<a ", out["js_link"])

    def test_assistant_bubbles_use_markdown_and_user_bubbles_stay_plain(self):
        src = APP_JS.read_text(encoding="utf-8")
        self.assertIn("m.role==='assistant'?'<div class=\"md-body\">'+renderMarkdown(m.content)+'</div>':esc(m.content)", src)
        self.assertIn("body.innerHTML = renderMarkdown(entry.content || '');", src)
        self.assertIn("body.textContent = entry.content || '';", src)
        css = (ROOT / "assets" / "app.css").read_text(encoding="utf-8")
        for cls in (".md-body", ".md-table-wrap", ".md-table", ".md-pre", ".md-code"):
            self.assertIn(cls, css)


if __name__ == "__main__":
    unittest.main()
