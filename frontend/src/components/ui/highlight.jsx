// Syntax colours for the code the screens show (YAML, JSON, Python; other text stays plain), with prism-react-renderer.
// `HighlightedText` renders a whole text (CodeBlock); `TokenSource` hands the tokens of each line to a render function
// (CodeListing, which draws its own line numbers and marks).
import { Highlight, themes } from 'prism-react-renderer';
import { useTheme } from '@mui/material/styles';
import { guessLanguage } from './guessLanguage';

const useCodeTheme = () => {
  const dark = useTheme().palette.mode === 'dark';
  const base = dark ? themes.vsDark : themes.vsLight;
  return { ...base, plain: { ...base.plain, backgroundColor: 'transparent', color: 'inherit' } };
};

const tokenSpans = (line, getTokenProps) => line.map((token, j) => {
  const { key: _key, ...props } = getTokenProps({ token });
  return <span key={j} {...props} />;
});

export function HighlightedText({ code, language }) {
  const theme = useCodeTheme();
  const text = String(code ?? '');
  return (
    <Highlight theme={theme} code={text} language={language || guessLanguage(text)}>
      {({ tokens, getTokenProps }) => tokens.map((line, i) => (
        <span key={i}>
          {tokenSpans(line, getTokenProps)}
          {i < tokens.length - 1 ? '\n' : ''}
        </span>
      ))}
    </Highlight>
  );
}

/** Calls `children(tokensByLine, spansOfLine)` once `code` is tokenised; `spansOfLine(line)` draws one line's tokens. */
export function TokenSource({ code, language, children }) {
  const theme = useCodeTheme();
  const text = String(code ?? '');
  return (
    <Highlight theme={theme} code={text} language={language || guessLanguage(text)}>
      {({ tokens, getTokenProps }) => children(tokens, (line) => tokenSpans(line, getTokenProps))}
    </Highlight>
  );
}
