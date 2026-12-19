// An image the API serves, loaded through the API client so the project (X-Project-Id) and auth headers apply: a
// plain <img src> sends neither, so project-scoped images answer 404 outside the default project. Returns an object
// URL (revoked when the url changes or the component unmounts), or null while loading or when the load failed
// (ISS-0222).
import { useEffect, useState } from 'react';
import { apiService } from '../services/api';

export const apiPath = (url) => String(url).replace(/^\/api\/v\d+/, '');

export default function useApiImage(url, params) {
  const [loaded, setLoaded] = useState({ key: null, src: null });
  const query = JSON.stringify(params || {});
  const key = url ? `${url}#${query}` : null;

  useEffect(() => {
    if (!url) return undefined;
    let cancelled = false;
    let objectUrl = null;
    apiService.request(apiPath(url), { params: JSON.parse(query), responseType: 'blob' })
      .then((blob) => {
        if (cancelled || !(blob instanceof Blob)) return;
        objectUrl = URL.createObjectURL(blob);
        setLoaded({ key: `${url}#${query}`, src: objectUrl });
      })
      .catch(() => {});
    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [url, query]);

  return loaded.key === key ? loaded.src : null;
}
