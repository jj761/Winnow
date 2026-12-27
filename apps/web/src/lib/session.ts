/** The current user, shared through TanStack Query under the key ['me']. */
import type { Me } from '@winnow/shared';
import { useQuery, useQueryClient } from '@tanstack/react-query';

import { api, ApiError } from './api.ts';

/** null means "no session yet" (the API answered 401). */
export function useMe() {
  return useQuery<Me | null>({
    queryKey: ['me'],
    queryFn: async () => {
      try {
        return await api.me();
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) return null;
        throw err;
      }
    },
    staleTime: 60_000,
  });
}

export function useSetMe() {
  const qc = useQueryClient();
  return (me: Me | null) => {
    qc.setQueryData(['me'], me);
    if (me === null || !me.onboarded) qc.removeQueries({ queryKey: ['feed'] });
  };
}
