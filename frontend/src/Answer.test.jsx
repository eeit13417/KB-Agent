// Tests for docs/specs/table-line-breaks.md, written from the spec alone.
import { readFileSync } from "node:fs";
import { describe, expect, test } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import Answer from "./Answer.jsx";

const render = (text) => renderToStaticMarkup(<Answer text={text} />);
const reference = (text) =>
  renderToStaticMarkup(
    <ReactMarkdown remarkPlugins={[remarkGfm]}>{text}</ReactMarkdown>,
  );

const BR = /<br\s*\/?>/gi;
const BR_ELEMENT = /<br[\s/>]/i;
const countBr = (html) => (html.match(BR) || []).length;

// Inner HTML of every element with the given tag name.
const innerOf = (html, tag) =>
  [...html.matchAll(new RegExp(`<${tag}(?:\\s[^>]*)?>([\\s\\S]*?)</${tag}>`, "g"))].map(
    (m) => m[1],
  );
const countElements = (html, tag) =>
  (html.match(new RegExp(`<${tag}[\\s>/]`, "g")) || []).length;

describe("Line breaks", () => {
  test("AC-1: a<br>b renders one br element between a and b and no &lt;br", () => {
    const html = render("a<br>b");
    expect(countBr(html)).toBe(1);
    expect(html).toMatch(/a\s*<br\s*\/?>\s*b/);
    expect(html).not.toContain("&lt;br");
  });

  test.each(["<br/>", "<br />", "<BR>", "<Br/>"])(
    "AC-2: %s renders one br element between a and b and no &lt;br",
    (tag) => {
      const html = render(`a${tag}b`);
      expect(countBr(html)).toBe(1);
      expect(html).toMatch(/a\s*<br\s*\/?>\s*b/);
      expect(html.toLowerCase()).not.toContain("&lt;br");
    },
  );

  test("AC-3: <br> in a table cell renders two br elements; table keeps one header and one body cell", () => {
    const html = render("| h |\n|---|\n| one<br>two<br>three |");
    expect(countElements(html, "table")).toBe(1);
    expect(countElements(html, "th")).toBe(1);
    expect(countElements(html, "td")).toBe(1);
    const [cell] = innerOf(html, "td");
    expect(countBr(cell)).toBe(2);
    expect(cell).toMatch(/one\s*<br\s*\/?>\s*two\s*<br\s*\/?>\s*three/);
    expect(html).not.toContain("&lt;br");
  });

  test("AC-4: a<br><br>b renders two br elements between a and b", () => {
    const html = render("a<br><br>b");
    expect(countBr(html)).toBe(2);
    expect(html).toMatch(/a\s*<br\s*\/?>\s*<br\s*\/?>\s*b/);
    expect(html).not.toContain("&lt;br");
  });

  test("AC-5: <br> in a list item renders a br element inside the li", () => {
    const html = render("- a<br>b");
    const items = innerOf(html, "li");
    expect(items).toHaveLength(1);
    expect(countBr(items[0])).toBe(1);
    expect(items[0]).toMatch(/a\s*<br\s*\/?>\s*b/);
    expect(html).not.toContain("&lt;br");
  });

  test("AC-5: <br> in a heading renders a br element inside the h2", () => {
    const html = render("## a<br>b");
    const headings = innerOf(html, "h2");
    expect(headings).toHaveLength(1);
    expect(countBr(headings[0])).toBe(1);
    expect(headings[0]).toMatch(/a\s*<br\s*\/?>\s*b/);
    expect(html).not.toContain("&lt;br");
  });

  test("AC-5: <br> in bold text renders a br element inside the strong", () => {
    const html = render("**a<br>b**");
    const strong = innerOf(html, "strong");
    expect(strong).toHaveLength(1);
    expect(countBr(strong[0])).toBe(1);
    expect(strong[0]).toMatch(/a\s*<br\s*\/?>\s*b/);
    expect(html).not.toContain("&lt;br");
  });
});

describe("Other HTML stays text", () => {
  test("AC-6: <b>bold</b> renders no b element and is shown as text", () => {
    const html = render("a <b>bold</b> c");
    expect(html).not.toMatch(/<b[\s>/]/);
    expect(html).toMatch(/&lt;b(&gt;|>)/);
    expect(html).toMatch(/&lt;\/b(&gt;|>)/);
    expect(html).toContain("bold");
  });

  test("AC-7: <img onerror> renders no img element and is shown as text", () => {
    const html = render("x <img src=x onerror=alert(1)> y");
    expect(html.toLowerCase()).not.toContain("<img");
    expect(html).toContain("&lt;img");
  });

  test("AC-7: <script> renders no script element and is shown as text", () => {
    const html = render("<script>alert(1)</script>");
    expect(html.toLowerCase()).not.toContain("<script");
    expect(html).toContain("&lt;script");
  });

  test('AC-8: <br class="x"> renders no br element', () => {
    const html = render('a<br class="x">b');
    expect(html).not.toMatch(BR_ELEMENT);
    expect(html).toContain("&lt;br");
  });

  test("AC-8: <brx> renders no br element", () => {
    const html = render("a<brx>b");
    expect(html).not.toMatch(BR_ELEMENT);
    expect(html).toContain("&lt;brx");
  });

  test("AC-9: <br> inside inline code renders no br element and shows <br> as text", () => {
    const html = render("`a<br>b`");
    expect(html).not.toMatch(BR_ELEMENT);
    const code = innerOf(html, "code");
    expect(code).toHaveLength(1);
    expect(code[0]).toMatch(/a&lt;br(&gt;|>)b/);
  });

  test("AC-9: <br> inside a fenced code block renders no br element and shows <br> as text", () => {
    const html = render("```\na<br>b\n```");
    expect(html).not.toMatch(BR_ELEMENT);
    expect(html).toContain("<pre");
    const code = innerOf(html, "code");
    expect(code).toHaveLength(1);
    expect(code[0]).toMatch(/a&lt;br(&gt;|>)b/);
  });
});

describe("Unchanged otherwise", () => {
  test("AC-10: text without <br> renders exactly as ReactMarkdown with remarkGfm", () => {
    const text = [
      "## A heading",
      "",
      "A paragraph with **bold** text and a [link](https://example.com/page).",
      "",
      "- first item",
      "- second item",
      "",
      "| Col A | Col B |",
      "|---|---|",
      "| one | two |",
      "",
      "Some `inline code` here.",
      "",
    ].join("\n");
    expect(render(text)).toBe(reference(text));
  });

  test("AC-11: an empty string renders without throwing", () => {
    expect(() => render("")).not.toThrow();
    expect(typeof render("")).toBe("string");
  });
});

describe("End to end", () => {
  test("AC-12: the Federal Register fixture renders its table, line breaks and links", () => {
    const text = readFileSync(
      new URL(
        "../../tests/fixtures/table-line-breaks/fedreg_overtime_reply.md",
        import.meta.url,
      ),
      "utf8",
    );
    const html = render(text);

    expect(countElements(html, "table")).toBe(1);
    const bodies = innerOf(html, "tbody");
    expect(bodies).toHaveLength(1);
    const rows = innerOf(bodies[0], "tr");
    expect(rows).toHaveLength(5);

    const lastCells = rows.map((row) => {
      const cells = innerOf(row, "td");
      return cells[cells.length - 1];
    });
    const brInLastColumn = lastCells.reduce((sum, cell) => sum + countBr(cell), 0);
    expect(brInLastColumn).toBe(6);

    expect(html).not.toContain("&lt;br");

    const urls = [
      "https://www.federalregister.gov/documents/2026/04/23/2026-07959/joint-employer-status-under-the-fair-labor-standards-act-family-and-medical-leave-act-and-migrant",
      "https://www.federalregister.gov/documents/2026/02/27/2026-03962/employee-or-independent-contractor-status-under-the-fair-labor-standards-act-family-and-medical",
      "https://www.federalregister.gov/documents/2025/07/02/2025-12316/application-of-the-fair-labor-standards-act-to-domestic-service",
      "https://www.federalregister.gov/documents/2026/11/17/2026-23370/modernizing-the-labor-market-test-and-improving-protections-for-us-workers-in-the-perm-immigrant",
      "https://www.federalregister.gov/documents/2026/03/27/2026-06017/improving-wage-protections-for-the-temporary-and-permanent-employment-of-certain-foreign-nationals",
    ];
    const hrefs = [...html.matchAll(/<a\s[^>]*href="([^"]*)"/g)].map((m) => m[1]);
    const frHrefs = hrefs.filter((h) => h.startsWith("https://www.federalregister.gov/"));
    expect(frHrefs).toHaveLength(5);
    for (const url of urls) {
      expect(frHrefs).toContain(url);
    }
  });
});
