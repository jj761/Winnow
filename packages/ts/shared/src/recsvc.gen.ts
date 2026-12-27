/* Generated from recsvc.openapi.json by `pnpm gen:types`. Do not edit by hand. */

export interface paths {
  '/admin/reload': {
    parameters: {
      query?: never;
      header?: never;
      path?: never;
      cookie?: never;
    };
    get?: never;
    put?: never;
    /** Reload */
    post: operations['reload_admin_reload_post'];
    delete?: never;
    options?: never;
    head?: never;
    patch?: never;
    trace?: never;
  };
  '/explain/{request_id}/{article_id}': {
    parameters: {
      query?: never;
      header?: never;
      path?: never;
      cookie?: never;
    };
    /** Explain */
    get: operations['explain_explain__request_id___article_id__get'];
    put?: never;
    post?: never;
    delete?: never;
    options?: never;
    head?: never;
    patch?: never;
    trace?: never;
  };
  '/health': {
    parameters: {
      query?: never;
      header?: never;
      path?: never;
      cookie?: never;
    };
    /** Health */
    get: operations['health_health_get'];
    put?: never;
    post?: never;
    delete?: never;
    options?: never;
    head?: never;
    patch?: never;
    trace?: never;
  };
  '/metrics': {
    parameters: {
      query?: never;
      header?: never;
      path?: never;
      cookie?: never;
    };
    /** Metrics */
    get: operations['metrics_metrics_get'];
    put?: never;
    post?: never;
    delete?: never;
    options?: never;
    head?: never;
    patch?: never;
    trace?: never;
  };
  '/onboard': {
    parameters: {
      query?: never;
      header?: never;
      path?: never;
      cookie?: never;
    };
    get?: never;
    put?: never;
    /** Onboard */
    post: operations['onboard_onboard_post'];
    delete?: never;
    options?: never;
    head?: never;
    patch?: never;
    trace?: never;
  };
  '/recommend': {
    parameters: {
      query?: never;
      header?: never;
      path?: never;
      cookie?: never;
    };
    get?: never;
    put?: never;
    /** Recommend */
    post: operations['recommend_recommend_post'];
    delete?: never;
    options?: never;
    head?: never;
    patch?: never;
    trace?: never;
  };
}
export type webhooks = Record<string, never>;
export interface components {
  schemas: {
    /**
     * ExplainResponse
     * @description How one shown article got onto its page (written by ``Engine._explain``).
     */
    ExplainResponse: {
      /** Because You Read */
      because_you_read: components['schemas']['Reason'][];
      /** Category */
      category: string | null;
      /** Explore */
      explore: boolean;
      /** Explore Prob */
      explore_prob: number | null;
      funnel: components['schemas']['Funnel'];
      /** Moved By Rerank */
      moved_by_rerank: number;
      /** P Click */
      p_click: number;
      /** Position */
      position: number;
      /** Ranker Rank */
      ranker_rank: number;
      /** Retrieval Cosine */
      retrieval_cosine: number | null;
      /** Retrieval Rank */
      retrieval_rank: number | null;
      /** Source */
      source: string;
    };
    /** Funnel */
    Funnel: {
      /** Candidates */
      candidates: number;
      /** Pool */
      pool: number;
      /** Ranked */
      ranked: number;
      /** Reranked */
      reranked: number;
      /** Shown */
      shown: number;
    };
    /** HTTPValidationError */
    HTTPValidationError: {
      /** Detail */
      detail?: components['schemas']['ValidationError'][];
    };
    /** HealthResponse */
    HealthResponse: {
      /** Catalog */
      catalog: number;
      /** Index */
      index: number;
      /** Model Version */
      model_version: string | null;
      /** Ready */
      ready: boolean;
      /** Redis */
      redis: boolean;
    };
    /** ItemOut */
    ItemOut: {
      /** Article Id */
      article_id: number;
      /** Explore */
      explore: boolean;
      /** Explore Prob */
      explore_prob: number | null;
      /** Features */
      features?: (number | null)[] | null;
      /** P Click */
      p_click: number | null;
      /** Position */
      position: number;
      /** Score */
      score: number;
      /** Source */
      source: string;
    };
    /** OnboardRequest */
    OnboardRequest: {
      /** Topics */
      topics: string[];
      /** User Id */
      user_id: string;
    };
    /** OnboardResponse */
    OnboardResponse: {
      /** As Of */
      as_of: number;
      /** Seeded */
      seeded: number[];
      /** User Id */
      user_id: string;
    };
    /** Reason */
    Reason: {
      /** Article Id */
      article_id: number;
      /**
       * Kind
       * @enum {string}
       */
      kind: 'read' | 'topic';
      /** Similarity */
      similarity: number;
      /** Title */
      title: string | null;
    };
    /** RecommendRequest */
    RecommendRequest: {
      /** Exclude Ids */
      exclude_ids?: number[];
      /**
       * Mode
       * @default winnow
       * @enum {string}
       */
      mode: 'winnow' | 'baseline';
      /**
       * N
       * @default 20
       */
      n: number;
      /** Request Id */
      request_id: string;
      /** Topics */
      topics?: string[];
      /** User Id */
      user_id: string;
    };
    /** RecommendResponse */
    RecommendResponse: {
      /** As Of */
      as_of: number;
      /** Counters As Of */
      counters_as_of: number | null;
      /** Feature Names */
      feature_names: string[];
      /** Items */
      items: components['schemas']['ItemOut'][];
      /** Model Version */
      model_version: string;
      /** N Candidates */
      n_candidates: number;
      /** Pool Size */
      pool_size: number;
      /** Request Id */
      request_id: string;
      /** Timings Ms */
      timings_ms: {
        [key: string]: number;
      };
    };
    /** ReloadRequest */
    ReloadRequest: {
      /** Version */
      version: string;
    };
    /** ValidationError */
    ValidationError: {
      /** Context */
      ctx?: Record<string, never>;
      /** Input */
      input?: unknown;
      /** Location */
      loc: (string | number)[];
      /** Message */
      msg: string;
      /** Error Type */
      type: string;
    };
  };
  responses: never;
  parameters: never;
  requestBodies: never;
  headers: never;
  pathItems: never;
}
export type $defs = Record<string, never>;
export interface operations {
  reload_admin_reload_post: {
    parameters: {
      query?: never;
      header?: {
        authorization?: string;
      };
      path?: never;
      cookie?: never;
    };
    requestBody: {
      content: {
        'application/json': components['schemas']['ReloadRequest'];
      };
    };
    responses: {
      /** @description Successful Response */
      200: {
        headers: {
          [name: string]: unknown;
        };
        content: {
          'application/json': {
            [key: string]: unknown;
          };
        };
      };
      /** @description Validation Error */
      422: {
        headers: {
          [name: string]: unknown;
        };
        content: {
          'application/json': components['schemas']['HTTPValidationError'];
        };
      };
    };
  };
  explain_explain__request_id___article_id__get: {
    parameters: {
      query?: never;
      header?: never;
      path: {
        request_id: string;
        article_id: number;
      };
      cookie?: never;
    };
    requestBody?: never;
    responses: {
      /** @description Successful Response */
      200: {
        headers: {
          [name: string]: unknown;
        };
        content: {
          'application/json': components['schemas']['ExplainResponse'];
        };
      };
      /** @description Validation Error */
      422: {
        headers: {
          [name: string]: unknown;
        };
        content: {
          'application/json': components['schemas']['HTTPValidationError'];
        };
      };
    };
  };
  health_health_get: {
    parameters: {
      query?: never;
      header?: never;
      path?: never;
      cookie?: never;
    };
    requestBody?: never;
    responses: {
      /** @description Successful Response */
      200: {
        headers: {
          [name: string]: unknown;
        };
        content: {
          'application/json': components['schemas']['HealthResponse'];
        };
      };
    };
  };
  metrics_metrics_get: {
    parameters: {
      query?: never;
      header?: never;
      path?: never;
      cookie?: never;
    };
    requestBody?: never;
    responses: {
      /** @description Successful Response */
      200: {
        headers: {
          [name: string]: unknown;
        };
        content: {
          'application/json': unknown;
        };
      };
    };
  };
  onboard_onboard_post: {
    parameters: {
      query?: never;
      header?: never;
      path?: never;
      cookie?: never;
    };
    requestBody: {
      content: {
        'application/json': components['schemas']['OnboardRequest'];
      };
    };
    responses: {
      /** @description Successful Response */
      200: {
        headers: {
          [name: string]: unknown;
        };
        content: {
          'application/json': components['schemas']['OnboardResponse'];
        };
      };
      /** @description Validation Error */
      422: {
        headers: {
          [name: string]: unknown;
        };
        content: {
          'application/json': components['schemas']['HTTPValidationError'];
        };
      };
    };
  };
  recommend_recommend_post: {
    parameters: {
      query?: never;
      header?: never;
      path?: never;
      cookie?: never;
    };
    requestBody: {
      content: {
        'application/json': components['schemas']['RecommendRequest'];
      };
    };
    responses: {
      /** @description Successful Response */
      200: {
        headers: {
          [name: string]: unknown;
        };
        content: {
          'application/json': components['schemas']['RecommendResponse'];
        };
      };
      /** @description Validation Error */
      422: {
        headers: {
          [name: string]: unknown;
        };
        content: {
          'application/json': components['schemas']['HTTPValidationError'];
        };
      };
    };
  };
}
