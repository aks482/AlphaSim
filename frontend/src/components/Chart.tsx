import { useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { ThemeContext } from "../theme";

function token(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export const color = {
  series1: () => token("--series-1"),
  series2: () => token("--series-2"),
  series3: () => token("--series-3"),
  positive: () => token("--positive"),
  negative: () => token("--negative"),
  band: () => token("--test-band"),
  ink3: () => token("--ink-3"),
};

/** A line trace with the fixed mark spec. */
export function line(x: unknown[], y: unknown[], name: string, lineColor: string, extra: object = {}): object {
  return { x, y, name, type: "scatter", mode: "lines", line: { color: lineColor, width: 2 }, ...extra };
}

/** A bar trace with the fixed mark spec: thin, rounded data end. */
export function bars(x: unknown[], y: unknown[], barColor: string | string[], extra: object = {}): object {
  return { x, y, type: "bar", marker: { color: barColor, cornerradius: 4 }, ...extra };
}

interface PlotProps {
  data: object[];
  layout?: object;
  height?: number;
  label: string;
}

export function Plot({ data, layout, height = 240, label }: PlotProps) {
  const element = useRef<HTMLDivElement>(null);
  const theme = useContext(ThemeContext);

  useEffect(() => {
    let cancelled = false;
    import("plotly.js-dist-min").then(({ default: Plotly }) => {
      if (cancelled || !element.current) return;
      const grid = token("--grid");
      const axis = token("--axis");
      const ink = token("--ink-3");
      const custom = (layout ?? {}) as { xaxis?: object; yaxis?: object; margin?: { t?: number } };
      Plotly.react(
        element.current,
        data,
        {
          autosize: true,
          height,
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: "rgba(0,0,0,0)",
          font: { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12, color: ink },
          hovermode: "x unified",
          hoverlabel: { bgcolor: token("--surface"), bordercolor: axis, font: { color: token("--ink"), size: 12 } },
          showlegend: data.length > 1,
          legend: { orientation: "h", x: 0, y: 1.14, font: { color: token("--ink-2") } },
          bargap: 0.45,
          ...custom,
          margin: { l: 52, r: 16, b: 28, ...custom.margin, t: Math.max(data.length > 1 ? 28 : 8, custom.margin?.t ?? 0) },
          xaxis: { showgrid: false, linecolor: axis, zeroline: false, ticks: "", ...custom.xaxis },
          yaxis: { gridcolor: grid, zerolinecolor: axis, linecolor: axis, automargin: true, ...custom.yaxis },
        },
        { displayModeBar: false, responsive: true },
      );
    });
    return () => {
      cancelled = true;
    };
  }, [data, layout, height, theme]);

  useEffect(() => {
    const node = element.current;
    return () => {
      if (node) import("plotly.js-dist-min").then(({ default: Plotly }) => Plotly.purge(node));
    };
  }, []);

  return <div ref={element} role="img" aria-label={label} style={{ height, width: "100%" }} />;
}

export interface TableView {
  columns: string[];
  rows: (string | number)[][];
}

interface CardProps {
  title: string;
  subtitle?: string;
  table?: TableView;
  children: ReactNode;
}

/** A chart with its title and a table view of the same numbers, so nothing relies on hover or color. */
export function ChartCard({ title, subtitle, table, children }: CardProps) {
  const [showTable, setShowTable] = useState(false);
  return (
    <section className="card p-3 min-w-0">
      <header className="flex items-start justify-between gap-3 mb-1">
        <div className="min-w-0">
          <h3 className="font-semibold text-[13px]">{title}</h3>
          {subtitle && <p className="text-xs" style={{ color: "var(--ink-3)" }}>{subtitle}</p>}
        </div>
        {table && (
          <button className="btn text-xs shrink-0" onClick={() => setShowTable(!showTable)} aria-pressed={showTable}>
            {showTable ? "Chart" : "Table"}
          </button>
        )}
      </header>
      {showTable && table ? (
        <div className="overflow-auto" style={{ maxHeight: 260 }}>
          <table className="data text-xs">
            <thead>
              <tr>{table.columns.map((c) => <th key={c}>{c}</th>)}</tr>
            </thead>
            <tbody>
              {table.rows.map((row, i) => (
                <tr key={i}>{row.map((cell, j) => <td key={j}>{cell}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        children
      )}
    </section>
  );
}
