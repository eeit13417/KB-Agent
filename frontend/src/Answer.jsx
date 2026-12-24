// An assistant's answer, rendered from Markdown (docs/specs/table-line-breaks.md).
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

// A bare <br>, <br/> or <br />, in any letter case; no attributes.
const BR_TAG = /^<br\s*\/?>$/i;

// Node types whose children are phrasing content, where a line break can flow. Block
// containers (root, blockquote, listItem) are left out, so a <br> on a line of its own
// stays text.
const PHRASING_PARENTS = new Set([
  "paragraph",
  "heading",
  "tableCell",
  "emphasis",
  "strong",
  "delete",
  "link",
  "linkReference",
]);

// Remark plugin: turns inline `html` nodes that are exactly a <br> into `break` nodes.
// Every other `html` node is untouched, and react-markdown shows it as text. Code and
// inline code are their own node types, so their text never changes.
function remarkBrToBreak() {
  const walk = (node) => {
    if (!node.children) return;
    const phrasing = PHRASING_PARENTS.has(node.type);
    node.children = node.children.map((child) => {
      if (phrasing && child.type === "html" && BR_TAG.test(child.value)) {
        return { type: "break", position: child.position };
      }
      walk(child);
      return child;
    });
  };
  return (tree) => walk(tree);
}

const REMARK_PLUGINS = [remarkGfm, remarkBrToBreak];

export default function Answer({ text }) {
  return <ReactMarkdown remarkPlugins={REMARK_PLUGINS}>{text}</ReactMarkdown>;
}
