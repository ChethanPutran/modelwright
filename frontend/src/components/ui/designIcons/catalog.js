// Icons the backend's catalogs name (Model Studio components and templates, pipeline stages and templates, data-pipeline
// steps), drawn in the style of the design files: 24×24, one 1.8 px round stroke. A backend test checks that every name
// a catalog sends has a drawing here or in another file of this folder.
export default {
  // Model Studio component categories
  dense: 'M5 4.5a2 2 0 1 0 0 4a2 2 0 1 0 0-4M5 15.5a2 2 0 1 0 0 4a2 2 0 1 0 0-4M19 10a2 2 0 1 0 0 4a2 2 0 1 0 0-4M7 7.3l10 3.9M7 16.7l10-3.9',
  convolution: 'M4 4h16v16H4zM4 12h8V4M8 4v8M4 8h8',
  recurrent: 'M17 3l3 3-3 3M20 6H9a5 5 0 0 0-5 5v1M7 21l-3-3 3-3M4 18h11a5 5 0 0 0 5-5v-1',
  attention: 'M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 9a3 3 0 1 0 0 6a3 3 0 1 0 0-6',
  embedding: 'M4 4h5v16H4zM4 9.3h5M4 14.6h5M13 8h7M13 12h7M13 16h4',
  normalise: 'M3 18c5 0 5-13 9-13s4 13 9 13M3 21h18',
  activation: 'M3 17h9l7-12M12 3v18',
  dropout: 'M7 4a3 3 0 1 0 0 6a3 3 0 1 0 0-6M17 14a3 3 0 1 0 0 6a3 3 0 1 0 0-6M14 4l6 6M20 4l-6 6M4 14l6 6M10 14l-6 6',
  reshape: 'M4 4h10v10H4zM14 9h6v11H9v-6',
  math: 'M5 7h6M8 4v6M14 7h6M5 14l5 5M10 14l-5 5M14 15h6M14 19h6',
  target: 'M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18M12 8a4 4 0 1 0 0 8a4 4 0 1 0 0-8M12 12h.01',
  gauge: 'M4 17a8 8 0 1 1 16 0M12 17l4-6M4 20h16',
  wave: 'M3 12c3-8 6-8 9 0s6 8 9 0',
  graphNet: 'M12 3a2 2 0 1 0 0 4a2 2 0 1 0 0-4M5 16a2 2 0 1 0 0 4a2 2 0 1 0 0-4M19 16a2 2 0 1 0 0 4a2 2 0 1 0 0-4M11 6.7l-5 9.5M13 6.7l5 9.5M7 18h10',
  exchange: 'M4 8h15M15 4l4 4-4 4M20 16H5M9 12l-4 4 4 4',
  points: 'M6 7h.01M12 4h.01M18 8h.01M9 12h.01M15 13h.01M5 17h.01M12 19h.01M19 18h.01',
  decisionTree: 'M9 3h6v5H9zM12 8v4M6 16v-4h12v4M3 16h6v5H3zM15 16h6v5h-6z',
  // Pipeline stages
  globe: 'M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18M3 12h18M12 3c4 4 4 14 0 18M12 3c-4 4-4 14 0 18',
  filterLines: 'M4 6h16M7 12h10M10 18h4',
  tokens: 'M3 7h5v10H3zM10 7h4v10h-4zM16 7h5v10h-5z',
  lossCurve: 'M4 4v16h16M7 6c1 8 5 10 12 10',
  sliders: 'M4 7h9M17 7h3M15 5a2 2 0 1 0 0 4a2 2 0 1 0 0-4M4 17h3M11 17h9M9 15a2 2 0 1 0 0 4a2 2 0 1 0 0-4',
  upload: 'M12 16V4M7 9l5-5 5 5M4 20h16',
  // Data-pipeline steps
  caption: 'M4 4h16v12H10l-5 4v-4H4zM8 8h8M8 12h5',
  copies: 'M9 9h11v11H9zM5 15H4V4h11v1',
  merge: 'M6 4v4l6 5v7M18 4v4l-6 5',
  joinCircles: 'M9 6a6 6 0 1 0 0 12a6 6 0 1 0 0-12M15 6a6 6 0 1 0 0 12a6 6 0 1 0 0-12',
  split: 'M12 20v-7L6 8V4M12 13l6-5V4',
  fileX: 'M5 3h10l4 4v14H5zM9.5 10.5l5 5M14.5 10.5l-5 5',
  resize: 'M14 4h6v6M20 4l-7 7M10 20H4v-6M4 20l7-7',
  crop: 'M7 2v15h15M2 7h15v15',
  boxMinus: 'M4 4h16v16H4zM8 12h8',
  boxPlus: 'M4 4h16v16H4zM8 12h8M12 8v8',
  pencil: 'M4 20l1-5L16 4l4 4L9 19zM13 7l4 4',
  sort: 'M7 4v16M3 16l4 4 4-4M14 6h7M14 12h5M14 18h3',
  // Kinds of data
  waveform: 'M4 10v4M8 6v12M12 3v18M16 7v10M20 10v4',
  film: 'M4 5h16v14H4zM8 5v14M16 5v14M4 12h4M16 12h4',
};
