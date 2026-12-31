const BULLET = /^\s*[-•*]\s+/;

// Groups the AI's lines into headings, lists and paragraphs. The words stay as written and are shown as text, never as HTML.
function blocksOf(text) {
  const blocks = [];
  for (const line of text.split('\n').filter((part) => part.trim())) {
    if (BULLET.test(line)) {
      const item = line.replace(BULLET, '');
      if (blocks.at(-1)?.type === 'list') blocks.at(-1).items.push(item);
      else blocks.push({ type: 'list', items: [item] });
    } else {
      blocks.push({ type: /^.{1,60}:\s*$/.test(line) ? 'heading' : 'text', text: line });
    }
  }
  return blocks;
}

export default function Explanation({ text }) {
  return (
    <div className="explanation">
      {blocksOf(text).map((block, index) => {
        if (block.type === 'list') return <ul key={index}>{block.items.map((item, i) => <li key={i}>{item}</li>)}</ul>;
        if (block.type === 'heading') return <h3 key={index}>{block.text}</h3>;
        return <p key={index}>{block.text}</p>;
      })}
    </div>
  );
}
