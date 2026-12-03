import { useContext, useEffect, useRef, useState } from "react";
import "monaco-editor/esm/vs/editor/editor.all.js";
import * as monaco from "monaco-editor/esm/vs/editor/editor.api";
import EditorWorker from "monaco-editor/esm/vs/editor/editor.worker?worker";
import { validate } from "../api";
import { ThemeContext } from "../theme";
import type { ExprProblem, FieldInfo, OperatorInfo } from "../types";

(self as unknown as { MonacoEnvironment: object }).MonacoEnvironment = { getWorker: () => new EditorWorker() };

const LANGUAGE = "alphaexpr";
let languageReady = false;
// The vocabulary changes with the dataset, so providers read it from here rather than capturing it.
let operatorByName = new Map<string, OperatorInfo>();
let fieldByName = new Map<string, FieldInfo>();

function setTokens() {
  monaco.languages.setMonarchTokensProvider(LANGUAGE, {
    operators: [...operatorByName.keys()],
    fields: [...fieldByName.keys()],
    tokenizer: {
      root: [
        [/[a-zA-Z_][\w.]*/, { cases: { "@operators": "keyword", "@fields": "type", "@default": "identifier" } }],
        [/\d*\.\d+([eE][-+]?\d+)?|\d+([eE][-+]?\d+)?/, "number"],
        [/"[^"\n]*"|'[^'\n]*'/, "string"],
        [/#.*$|\/\/.*$/, "comment"],
      ],
    },
  } as monaco.languages.IMonarchLanguage);
}

function setVocabulary(operators: OperatorInfo[], fields: FieldInfo[]) {
  operatorByName = new Map(operators.map((o) => [o.name, o]));
  fieldByName = new Map(fields.map((f) => [f.name, f]));
  if (languageReady) setTokens();
}

function registerLanguage() {
  if (languageReady) return;
  languageReady = true;

  monaco.languages.register({ id: LANGUAGE });
  setTokens();
  monaco.languages.setLanguageConfiguration(LANGUAGE, {
    comments: { lineComment: "#" },
    brackets: [["(", ")"]],
    autoClosingPairs: [
      { open: "(", close: ")" },
      { open: '"', close: '"' },
      { open: "'", close: "'" },
    ],
  });

  monaco.languages.registerCompletionItemProvider(LANGUAGE, {
    provideCompletionItems(model, position) {
      const word = model.getWordUntilPosition(position);
      const range = new monaco.Range(position.lineNumber, word.startColumn, position.lineNumber, word.endColumn);
      const suggestions: monaco.languages.CompletionItem[] = [
        ...[...operatorByName.values()].map((o) => ({
          label: o.name,
          kind: monaco.languages.CompletionItemKind.Function,
          detail: o.signature,
          documentation: `${o.doc}\n\nExample: ${o.example}`,
          insertText: `${o.name}($0)`,
          insertTextRules: monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet,
          range,
        })),
        ...[...fieldByName.values()].map((f) => ({
          label: f.name,
          kind: monaco.languages.CompletionItemKind.Field,
          detail: `${f.category} · ${f.unit}`,
          documentation: `${f.description}\n\nFrom ${f.first_date ?? "n/a"}, covers ${(f.coverage * 100).toFixed(0)}% of stock-days.`,
          insertText: f.name,
          range,
        })),
      ];
      return { suggestions };
    },
  });

  monaco.languages.registerHoverProvider(LANGUAGE, {
    provideHover(model, position) {
      const word = model.getWordAtPosition(position);
      if (!word) return null;
      const operator = operatorByName.get(word.word);
      if (operator) {
        return {
          contents: [{ value: `\`${operator.signature}\`` }, { value: operator.doc }, { value: `Example: \`${operator.example}\`` }],
        };
      }
      const field = fieldByName.get(word.word);
      if (field) {
        return {
          contents: [
            { value: `**${field.name}** · ${field.category} · ${field.unit}` },
            { value: field.description },
            { value: `From ${field.first_date ?? "n/a"}, covers ${(field.coverage * 100).toFixed(0)}% of stock-days.` },
          ],
        };
      }
      return null;
    },
  });

  monaco.editor.defineTheme("alpha-light", {
    base: "vs",
    inherit: true,
    rules: [
      { token: "keyword", foreground: "184f95" },
      { token: "type", foreground: "006300" },
      { token: "number", foreground: "52514e" },
      { token: "string", foreground: "a84a1f" },
      { token: "comment", foreground: "6f6e69", fontStyle: "italic" },
    ],
    colors: { "editor.background": "#fcfcfb", "editorLineNumber.foreground": "#c3c2b7" },
  });
  monaco.editor.defineTheme("alpha-dark", {
    base: "vs-dark",
    inherit: true,
    rules: [
      { token: "keyword", foreground: "86b6ef" },
      { token: "type", foreground: "6fd08c" },
      { token: "number", foreground: "c3c2b7" },
      { token: "string", foreground: "ec835a" },
      { token: "comment", foreground: "9a9890", fontStyle: "italic" },
    ],
    colors: { "editor.background": "#1a1a19", "editorLineNumber.foreground": "#383835" },
  });
}

interface Props {
  value: string;
  onChange: (value: string) => void;
  onRun: () => void;
  operators: OperatorInfo[];
  fields: FieldInfo[];
  serverErrors: ExprProblem[];
  dataset: string;
}

export default function Editor({ value, onChange, onRun, operators, fields, serverErrors, dataset }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const editor = useRef<monaco.editor.IStandaloneCodeEditor | null>(null);
  const theme = useContext(ThemeContext);
  const latestRun = useRef(onRun);
  latestRun.current = onRun;
  const latestChange = useRef(onChange);
  latestChange.current = onChange;
  const [problems, setProblems] = useState<{ errors: ExprProblem[]; warnings: ExprProblem[] }>({ errors: [], warnings: [] });

  useEffect(() => {
    if (!host.current) return;
    setVocabulary(operators, fields);
    registerLanguage();
    const instance = monaco.editor.create(host.current, {
      value,
      language: LANGUAGE,
      theme: theme === "dark" ? "alpha-dark" : "alpha-light",
      minimap: { enabled: false },
      lineNumbers: "on",
      lineNumbersMinChars: 2,
      glyphMargin: false,
      folding: false,
      scrollBeyondLastLine: false,
      wordWrap: "on",
      fontSize: 13,
      fontFamily: 'ui-monospace, "Cascadia Code", Consolas, monospace',
      automaticLayout: true,
      overviewRulerLanes: 0,
      renderLineHighlight: "none",
      padding: { top: 8, bottom: 8 },
      fixedOverflowWidgets: true,
      ariaLabel: "Alpha expression",
    });
    instance.onDidChangeModelContent(() => latestChange.current(instance.getValue()));
    instance.addAction({
      id: "alpha.run",
      label: "Simulate",
      keybindings: [monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter],
      run: () => latestRun.current(),
    });
    editor.current = instance;
    return () => {
      instance.getModel()?.dispose();
      instance.dispose();
      editor.current = null;
    };
    // The editor is created once; later values arrive through the sync effect below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    setVocabulary(operators, fields);
  }, [operators, fields]);

  useEffect(() => {
    monaco.editor.setTheme(theme === "dark" ? "alpha-dark" : "alpha-light");
  }, [theme]);

  useEffect(() => {
    const instance = editor.current;
    if (instance && instance.getValue() !== value) instance.setValue(value);
  }, [value]);

  // Checks are served by the same code that runs the simulation, so the editor can't disagree with it.
  useEffect(() => {
    if (!value.trim()) {
      setProblems({ errors: [], warnings: [] });
      return;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => {
      validate(value, dataset, controller.signal)
        .then((r) => setProblems({ errors: r.errors, warnings: r.warnings }))
        .catch(() => undefined);
    }, 250);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [value, dataset]);

  const errors = serverErrors.length ? serverErrors : problems.errors;

  useEffect(() => {
    const model = editor.current?.getModel();
    if (!model) return;
    const marker = (p: ExprProblem, severity: monaco.MarkerSeverity) => {
      const start = model.getPositionAt(p.start);
      const end = model.getPositionAt(Math.max(p.end, p.start + 1));
      return { message: p.message, severity, startLineNumber: start.lineNumber, startColumn: start.column, endLineNumber: end.lineNumber, endColumn: end.column };
    };
    monaco.editor.setModelMarkers(model, "alpha", [
      ...errors.map((p) => marker(p, monaco.MarkerSeverity.Error)),
      ...problems.warnings.map((p) => marker(p, monaco.MarkerSeverity.Warning)),
    ]);
  }, [errors, problems.warnings]);

  return (
    <div>
      <div ref={host} className="card overflow-hidden" style={{ height: 150 }} />
      <div className="mt-1 text-xs space-y-0.5" aria-live="polite">
        {errors.map((p, i) => (
          <p key={i} style={{ color: "var(--ink-2)" }}>
            <span style={{ color: "var(--critical)" }} aria-hidden>✕ </span>{p.message}
          </p>
        ))}
        {problems.warnings.map((p, i) => (
          <p key={i} style={{ color: "var(--ink-2)" }}>
            <span style={{ color: "var(--warning)" }} aria-hidden>▲ </span>{p.message}
          </p>
        ))}
      </div>
    </div>
  );
}
