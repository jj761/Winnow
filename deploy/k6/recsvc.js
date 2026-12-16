// Load test for recsvc's POST /recommend at a fixed arrival rate.
//   docker run --rm --network winnow_default -v "$PWD/deploy/k6:/scripts" grafana/k6 \
//     run -e BASE=http://recsvc:8000 -e RATE=100 -e DURATION=5m /scripts/recsvc.js
// Users: RETURNING_SHARE of requests come from users with history (the simulated users made by
// `winnow serve simulate`, ids sim-<seed>-<i>); the rest are new users.
import http from 'k6/http';
import { check } from 'k6';

const RATE = Number(__ENV.RATE || 100);
const DURATION = __ENV.DURATION || '5m';
const BASE = __ENV.BASE || 'http://localhost:8000';
const RETURNING_SHARE = Number(__ENV.RETURNING_SHARE || 0.7);
const SIM_SEEDS = Number(__ENV.SIM_SEEDS || 2);
const SIM_USERS = Number(__ENV.SIM_USERS || 100);

export const options = {
  discardResponseBodies: true,
  scenarios: {
    warmup: {
      executor: 'constant-arrival-rate',
      rate: Math.max(1, Math.round(RATE / 5)),
      timeUnit: '1s',
      duration: '30s',
      preAllocatedVUs: 20,
      maxVUs: 100,
      tags: { phase: 'warmup' },
    },
    steady: {
      executor: 'constant-arrival-rate',
      rate: RATE,
      timeUnit: '1s',
      duration: DURATION,
      startTime: '30s',
      preAllocatedVUs: 50,
      maxVUs: 400,
      tags: { phase: 'steady' },
    },
  },
  thresholds: {
    'http_req_duration{phase:steady}': ['p(99)<50'],
    'http_req_failed{phase:steady}': ['rate<0.001'],
  },
  summaryTrendStats: ['avg', 'p(50)', 'p(95)', 'p(99)', 'max'],
};

function userId() {
  if (Math.random() < RETURNING_SHARE) {
    const seed = Math.floor(Math.random() * SIM_SEEDS);
    return `sim-${seed}-${Math.floor(Math.random() * SIM_USERS)}`;
  }
  return `load-new-${__VU}-${__ITER}`;
}

export default function () {
  const body = JSON.stringify({
    request_id: `k6-${__VU}-${__ITER}-${Date.now()}`,
    user_id: userId(),
    n: 20,
  });
  const res = http.post(`${BASE}/recommend`, body, {
    headers: { 'Content-Type': 'application/json' },
  });
  check(res, { 'status 200': (r) => r.status === 200 });
}
