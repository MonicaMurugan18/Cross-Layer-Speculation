import { useState } from "react";

const EXAMPLE_QUERIES = [
  { label: "Simple", query: "Is the laptop available?" },
  { label: "Medium", query: "Find the laptop price and check its inventory." },
  { label: "Complex", query: "Search for wireless headphones, get their price, check inventory, read reviews, and calculate shipping to New York." },
];

export default function QueryForm({ onSubmit, loading }) {
  const [query, setQuery] = useState("");

  function handleSubmit(e) {
    e.preventDefault();
    const trimmed = query.trim();
    if (!trimmed || loading) return;
    onSubmit(trimmed);
  }

  return (
    <form className="query-form" onSubmit={handleSubmit}>
      <div className="query-row">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask the agent... e.g. Is the laptop available?"
          disabled={loading}
          maxLength={500}
        />
        <button type="submit" disabled={loading || !query.trim()}>
          {loading ? "Running..." : "Send"}
        </button>
      </div>
      <div className="example-row">
        <span>Try:</span>
        {EXAMPLE_QUERIES.map((ex) => (
          <button
            type="button"
            key={ex.label}
            className="example-chip"
            disabled={loading}
            onClick={() => setQuery(ex.query)}
          >
            {ex.label}
          </button>
        ))}
      </div>
    </form>
  );
}
