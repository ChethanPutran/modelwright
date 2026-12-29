// A reply of the assistant, written in Markdown (with tables, task lists and strikethrough). The text comes from a model
// that has read the project's data, so it is not trusted: HTML in it is shown as text (react-markdown's default) and an
// image is only named, because loading it would call an address the model chose.
import { Box, Link } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { MONO_STACK } from '../Theme';
import { linkTarget } from './markdownLinks.js';

const PLUGINS = [remarkGfm];

const COMPONENTS = {
  a: ({ href, children }) => {
    const target = linkTarget(href);
    if (!target) return <>{children}</>;
    return target.to
      ? <Link component={RouterLink} to={target.to}>{children}</Link>
      : <Link href={target.href} target="_blank" rel="noopener noreferrer">{children}</Link>;
  },
  img: ({ alt }) => <em>{alt ? `[image: ${alt}]` : '[image]'}</em>,
  // Wide tables scroll inside the message.
  table: ({ children }) => <Box sx={{ overflowX: 'auto' }}><table>{children}</table></Box>,
};

const SX = {
  minWidth: 0, overflowWrap: 'anywhere', lineHeight: 1.5,
  '& > *': { my: '8px' }, '& > :first-of-type': { mt: 0 }, '& > :last-child': { mb: 0 },
  '& h1, & h2, & h3, & h4, & h5, & h6': { fontSize: '1.08em', fontWeight: 600, lineHeight: 1.35, mt: '12px', mb: '4px' },
  '& p': { whiteSpace: 'pre-line' }, // models break lines without the blank line Markdown asks for
  '& ul, & ol': { pl: '20px' }, '& li': { my: '2px' }, '& li > p': { my: '2px' }, '& li > ul, & li > ol': { my: '2px' },
  '& ul.contains-task-list': { pl: '4px', listStyle: 'none' },
  '& code': { fontFamily: MONO_STACK, fontSize: '0.92em', bgcolor: 'action.selected', borderRadius: '4px', px: '4px', py: '1px' },
  '& pre': { bgcolor: 'action.selected', borderRadius: '6px', p: '8px 10px', overflowX: 'auto' },
  '& pre code': { bgcolor: 'transparent', p: 0, whiteSpace: 'pre', overflowWrap: 'normal' },
  '& blockquote': { mx: 0, pl: '10px', borderLeft: 3, borderColor: 'divider', color: 'text.secondary' },
  '& table': { borderCollapse: 'collapse' },
  '& th, & td': { border: 1, borderColor: 'divider', p: '3px 8px', textAlign: 'left', overflowWrap: 'normal' },
  '& th': { fontWeight: 600 },
  '& hr': { border: 0, borderTop: 1, borderColor: 'divider' },
};

export default function Markdown({ text, sx }) {
  return (
    <Box sx={{ ...SX, ...sx }}>
      <ReactMarkdown remarkPlugins={PLUGINS} components={COMPONENTS}>{text}</ReactMarkdown>
    </Box>
  );
}
