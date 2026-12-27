// The request body "Try it" sends, by the kind of input the model takes and the route chosen.
//   image_folder  { images: [base64] }                                  (graph models on images)
//   image_text    /caption  { image: base64, prompt? }                  (captioning models: a picture and a question)
//                 /predict  { inputs: [base64], parameters: { prompt? } }
//   otherwise     the JSON the user typed
// An empty prompt is left out, so the server uses the prompt the model was trained with.
export function buildTryBody({ inputKind, route, image, prompt, json }) {
  const question = (prompt || '').trim();
  if (inputKind === 'image_folder') return { images: [image] };
  if (inputKind === 'image_text') {
    if (route === '/predict') return { inputs: [image], parameters: question ? { prompt: question } : {} };
    return question ? { image, prompt: question } : { image };
  }
  return JSON.parse(json || '{}');
}

// True when the input is a picture the user must choose before sending.
export const needsImage = (inputKind) => inputKind === 'image_folder' || inputKind === 'image_text';

/** What the empty JSON field shows: the shape of the body the model server takes. */
export const bodyPlaceholder = (inputKind) => (inputKind === 'tabular' ? '{"inputs": [{"column": value, …}]}' : '{"prompt": "…"}');
