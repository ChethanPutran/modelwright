// Lists the backend answers as a plain array take their page by offset; a page shorter than `size` is the last one.
export const offsetPage = (size, read) => async (position) => {
  const offset = position ?? 0;
  const items = await read({ limit: size, offset });
  return { items, next: items.length >= size ? offset + items.length : null };
};
