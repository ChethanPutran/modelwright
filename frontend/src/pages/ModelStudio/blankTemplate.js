// The template a new model starts from: the blank graph, else the first one that has a package.
export const blankTemplate = (templates) => templates.find((t) => t.id === 'blank' && t.package) || templates.find((t) => t.package);
