const API_BASE = "/api";

// ── Auth token management ──
// Access token is stored in memory (not localStorage) for XSS protection.
// It's set by AuthContext after login/signup/refresh.

let _accessToken: string | null = null;

export function setAccessToken(token: string | null) {
  _accessToken = token;
}

export function getAccessToken(): string | null {
  return _accessToken;
}

// ── Core request function with auth ──

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(options?.headers as Record<string, string>),
  };

  if (_accessToken) {
    headers["Authorization"] = `Bearer ${_accessToken}`;
  }

  // Don't set Content-Type for FormData (browser sets it with boundary)
  if (options?.body instanceof FormData) {
    delete headers["Content-Type"];
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  });

  if (res.status === 401 && _accessToken) {
    // Try to refresh the token
    const refreshToken = localStorage.getItem("nexus_refresh_token");
    if (refreshToken) {
      try {
        const refreshRes = await fetch(`${API_BASE}/auth/refresh`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ refresh_token: refreshToken }),
        });
        if (refreshRes.ok) {
          const data = await refreshRes.json();
          _accessToken = data.access_token;
          localStorage.setItem("nexus_refresh_token", data.refresh_token);

          // Retry original request with new token
          const retryHeaders: Record<string, string> = { ...headers, Authorization: `Bearer ${data.access_token}` };
          if (options?.body instanceof FormData) {
            delete retryHeaders["Content-Type"];
          }
          const retryRes = await fetch(`${API_BASE}${path}`, {
            ...options,
            headers: retryHeaders,
          });
          if (!retryRes.ok) {
            const body = await retryRes.text();
            throw new Error(`API ${retryRes.status}: ${body}`);
          }
          return retryRes.json();
        }
      } catch {
        // Refresh failed — clear auth and redirect to login
      }
      _accessToken = null;
      localStorage.removeItem("nexus_refresh_token");
      window.location.href = "/login";
      throw new Error("Session expired");
    }
  }

  if (!res.ok) {
    const body = await res.text();
    throw new Error(`API ${res.status}: ${body}`);
  }
  return res.json();
}

// ── Types ──

export interface Session {
  id: string;
  org_id: string;
  title: string;
  session_type: string;
  meeting_type: string;
  status: string;
  media_url: string | null;
  duration_ms: number | null;
  speaker_count: number | null;
  participant_count: number | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface Signal {
  id: number;
  session_id: string;
  speaker_id: string | null;
  speaker_label: string | null;
  agent: string;
  signal_type: string;
  value: number | null;
  value_text: string;
  confidence: number;
  window_start_ms: number;
  window_end_ms: number;
  metadata: Record<string, unknown> | null;
  created_at: string;
}

export interface Alert {
  id: string;
  session_id: string;
  speaker_id: string | null;
  speaker_label: string | null;
  alert_type: string;
  severity: string;
  title: string;
  description: string;
  evidence: Record<string, unknown> | null;
  timestamp_ms: number;
  acknowledged: boolean;
  created_at: string;
}

export interface TranscriptSegment {
  id: string;
  session_id: string;
  speaker_id: string | null;
  speaker_label: string | null;
  segment_index: number;
  start_ms: number;
  end_ms: number;
  text: string;
  word_count: number | null;
  sentiment: string | null;
  sentiment_score: number | null;
}

export interface Report {
  id: string;
  session_id: string;
  report_type: string;
  content: {
    general_summary?: string[];
    notes?: Array<{
      topic?: string;
      summary?: string;
      details?: Array<{
        speaker?: string;
        text?: string;
        timestamp?: string;
        sub_details?: string[];
      }>;
    }>;
    action_items?: Array<{
      assignee?: string;
      task?: string;
      deadline?: string | null;
      timestamp?: string;
      context?: string;
    }>;
    executive_summary?: string;
    key_facts?: Array<{
      type?: string;
      speaker?: string;
      text?: string;
      timestamp?: string;
      status?: string;
    }>;
    key_moments?: Array<{
      time_description?: string;
      description?: string;
      significance?: string;
      signals_involved?: string[];
    }>;
    cross_modal_insights?: Array<string | {
      insight?: string;
      modalities?: string[];
      type?: string;
      significance?: string;
    }>;
    recommendations?: Array<string | {
      priority?: string;
      action?: string;
      rationale?: string;
    }>;
    speaker_analyses?: Record<string, {
      role?: string;
      behavioral_profile?: string;
      voice_patterns?: string;
      body_language?: string;
      key_moments?: string[];
    }>;
    risk_assessment?: {
      risk_level?: string;
      risk_score?: number;
      false_confession_risk?: string;
      contributing_factors?: Array<{
        factor: string;
        present: boolean;
        detail?: string;
      }>;
      ethical_note?: string;
    };
    contamination_timeline?: Array<{
      term?: string;
      timestamps?: string[];
      context?: string;
    }>;
    technique_analysis?: {
      primary?: string;
      peace_markers?: number;
      reid_markers?: number;
      coercive_markers?: number;
      assessment?: string;
    };
    deal_assessment?: {
      close_probability?: number;
      stage_reached?: string;
      buying_signals?: string[];
      unresolved_objections?: string[];
    };
    objection_handling?: Array<{
      objection?: string;
      handling_quality?: string;
      resolved?: boolean;
    }>;
    contradiction_analysis?: Array<{
      speaker?: string;
      statement_a?: { text?: string; timestamp?: string; voice_stress?: number };
      statement_b?: { text?: string; timestamp?: string; voice_stress?: number };
      contradiction_type?: string;
      voice_delta?: string;
      significance?: string;
    }>;
    voice_text_correlations?: Array<{
      timestamp?: string;
      speaker?: string;
      anomaly_type?: string;
      anomaly_value?: string;
      transcript_text?: string;
      additional_signals?: string;
      context?: string;
    }>;
    raw_response?: string;
    entities?: {
      people?: Array<{ name: string; role: string; first_mention_ms: number }>;
      companies?: Array<{ name: string; context: string; first_mention_ms: number }>;
      products_services?: Array<{ name: string; context: string }>;
      topics?: Array<{ name: string; start_ms: number; end_ms: number }>;
      objections?: Array<{ text: string; timestamp_ms: number; resolved: boolean }>;
      commitments?: Array<{ text: string; speaker: string; timestamp_ms: number }>;
      key_terms?: string[];
    };
    signal_graph?: {
      nodes: Array<Record<string, unknown>>;
      edges: Array<Record<string, unknown>>;
      stats?: Record<string, unknown>;
    };
    key_paths?: Array<{
      nodes: Array<{ id: string; type: string; label: string; agent: string | null; confidence: number | null; timestamp_ms: number }>;
      description: string;
      score: number;
    }>;
    graph_analytics?: Record<string, unknown>;
  };
  narrative: string | null;
  generated_at: string;
}

export interface SessionDetail {
  session: Session;
  signal_count: number;
  signals_by_agent: Record<string, number>;
  alerts: Alert[];
  alert_count: number;
  has_report: boolean;
  transcript_segment_count: number;
}

// ── API Functions ──

export async function listSessions(params?: {
  limit?: number;
  offset?: number;
  status?: string;
  meeting_type?: string;
  session_type?: string;
}): Promise<{ sessions: Session[]; total: number; limit: number; offset: number }> {
  const search = new URLSearchParams();
  if (params?.limit) search.set("limit", String(params.limit));
  if (params?.offset) search.set("offset", String(params.offset));
  if (params?.status) search.set("status", params.status);
  if (params?.meeting_type) search.set("meeting_type", params.meeting_type);
  if (params?.session_type) search.set("session_type", params.session_type);
  const qs = search.toString();
  return request(`/sessions${qs ? `?${qs}` : ""}`);
}

export async function getSession(id: string): Promise<SessionDetail> {
  return request(`/sessions/${id}`);
}

export async function getSessionProgress(id: string): Promise<{ pipeline_step: string | null }> {
  return request(`/sessions/${id}/progress`);
}

export async function getSignals(
  id: string,
  params?: { agent?: string; signal_type?: string; limit?: number; offset?: number }
): Promise<{ session_id: string; signals: Signal[]; count: number }> {
  const search = new URLSearchParams();
  if (params?.agent) search.set("agent", params.agent);
  if (params?.signal_type) search.set("signal_type", params.signal_type);
  if (params?.limit) search.set("limit", String(params.limit));
  if (params?.offset) search.set("offset", String(params.offset));
  const qs = search.toString();
  return request(`/sessions/${id}/signals${qs ? `?${qs}` : ""}`);
}

export async function getTranscript(
  id: string
): Promise<{ session_id: string; segments: TranscriptSegment[]; count: number }> {
  return request(`/sessions/${id}/transcript`);
}

export interface VideoSignal {
  signal_type: string;
  value: number;
  value_text: string;
  confidence: number;
  speaker_id: string;
  speaker_name?: string;
  registry_id?: string;
  start_ms: number;
  end_ms: number;
  agent: string;
  metadata?: Record<string, unknown>;
}

export interface SpeakerInfo {
  speaker_label: string;
  display_name: string;
  role: string;
  company: string;
  grid_position: string;
  registry_id: string;
  thumbnail_url: string;
  match_method: string;
  match_confidence: number;
}

export async function getVideoSignals(
  id: string
): Promise<{ session_id: string; signals: VideoSignal[] }> {
  return request(`/sessions/${id}/video-signals`);
}

export async function getVideoSpeakers(
  id: string
): Promise<{ session_id: string; speakers: SpeakerInfo[] }> {
  return request(`/sessions/${id}/video-speakers`);
}

export async function getReport(
  id: string,
  regenerate = false
): Promise<{ session_id: string; report: Report }> {
  const result = await request<{ session_id: string; report: Report }>(
    `/sessions/${id}/report${regenerate ? "?regenerate=true" : ""}`
  );
  // API may return content as JSON string — parse it
  if (result.report && typeof (result.report.content as unknown) === "string") {
    const raw = result.report.content as unknown as string;
    try {
      result.report.content = JSON.parse(raw) as Report["content"];
    } catch {
      result.report.content = { executive_summary: raw };
    }
  }
  return result;
}

export async function uploadSession(
  file: File,
  title: string,
  meetingType: string,
  config?: Record<string, unknown>,
): Promise<{
  session_id: string;
  status: string;
  title: string;
  meeting_type: string;
}> {
  const form = new FormData();
  form.append("file", file);
  form.append("title", title);
  form.append("meeting_type", meetingType);
  if (config) {
    form.append("config", JSON.stringify(config));
  }

  return request("/sessions", { method: "POST", body: form });
}

// Raw segment straight from the transcriber — no DB IDs, speaker field not speaker_id
export interface QuickSegment {
  speaker: string;   // "Speaker_0", "Speaker_1", …
  start_ms: number;
  end_ms: number;
  text: string;
}

export async function quickTranscribe(
  file: File,
  config: Record<string, unknown>
): Promise<{
  segments: QuickSegment[];
  speakers: string[];
  duration_seconds: number;
  backend: string;
  model: string;
}> {
  const form = new FormData();
  form.append("file", file);
  form.append("config", JSON.stringify(config));
  return request("/quick-transcribe", { method: "POST", body: form });
}

export async function getHealth(): Promise<{
  status: string;
  database: string;
  agents: Record<string, string>;
}> {
  return request("/health");
}

export async function verifyEmail(token: string): Promise<{ success: boolean; message: string }> {
  return request(`/auth/verify-email?token=${encodeURIComponent(token)}`);
}

export async function getProfile(): Promise<{
  id: string; email: string; full_name: string; role: string;
  company: string | null; avatar_url: string | null;
  created_at: string | null; last_login_at: string | null;
}> {
  return request("/auth/me");
}

export async function updateProfile(data: {
  full_name?: string; company?: string;
}): Promise<{ id: string; email: string; full_name: string; role: string; company: string | null }> {
  return request("/auth/me", { method: "PUT", body: JSON.stringify(data) });
}

export async function changePassword(
  current_password: string, new_password: string
): Promise<{ success: boolean }> {
  return request("/auth/change-password", {
    method: "PUT",
    body: JSON.stringify({ current_password, new_password }),
  });
}

export async function forgotPassword(email: string): Promise<{ message: string }> {
  return request("/auth/forgot-password", { method: "POST", body: JSON.stringify({ email }) });
}

export async function resetPassword(
  token: string, new_password: string
): Promise<{ success: boolean; message: string }> {
  return request("/auth/reset-password", { method: "POST", body: JSON.stringify({ token, new_password }) });
}

export async function resendVerification(email: string): Promise<{ message: string }> {
  return request("/auth/resend-verification", { method: "POST", body: JSON.stringify({ email }) });
}

// ── API Tokens ──

export interface ApiKey {
  id: string;
  name: string;
  masked_key: string;
  key_prefix: string;
  key_last4: string;
  rate_limit_per_min: number;
  request_count: number;
  role: string | null;
  last_used_at: string | null;
  expires_at: string | null;
  revoked_at: string | null;
  active: boolean;
  created_at: string | null;
}

export interface ApiKeyCreated {
  id: string;
  name: string;
  key: string; // plaintext — shown once
  key_prefix: string;
  last4: string;
  rate_limit_per_min: number;
  expires_at: string | null;
  created_at: string | null;
}

export async function listApiKeys(): Promise<{ api_keys: ApiKey[] }> {
  return request("/v1/api-keys");
}

export async function createApiKey(
  name: string, rate_limit_per_min?: number, expires_in_days?: number
): Promise<ApiKeyCreated> {
  return request("/v1/api-keys", {
    method: "POST",
    body: JSON.stringify({ name, rate_limit_per_min, expires_in_days }),
  });
}

export async function revokeApiKey(id: string): Promise<{ id: string; revoked: boolean }> {
  return request(`/v1/api-keys/${id}`, { method: "DELETE" });
}

// ── Webhooks ──

export interface WebhookEndpoint {
  id: string;
  url: string;
  description: string | null;
  active: boolean;
  created_at: string | null;
  last_delivery_at: string | null;
}

export interface WebhookEndpointCreated extends WebhookEndpoint {
  secret: string; // whsec_… — shown once
}

export interface WebhookDelivery {
  id: string;
  session_id: string | null;
  event: string;
  callback_url: string;
  attempts: number;
  delivered: boolean;
  last_status: number | null;
  last_error: string | null;
  created_at: string | null;
  delivered_at: string | null;
}

export async function listWebhooks(): Promise<{ webhooks: WebhookEndpoint[] }> {
  return request("/v1/webhooks");
}

export async function createWebhook(
  url: string, description?: string
): Promise<WebhookEndpointCreated> {
  return request("/v1/webhooks", {
    method: "POST",
    body: JSON.stringify({ url, description }),
  });
}

export async function updateWebhook(
  id: string, patch: { url?: string; active?: boolean; description?: string }
): Promise<WebhookEndpoint> {
  return request(`/v1/webhooks/${id}`, { method: "PATCH", body: JSON.stringify(patch) });
}

export async function deleteWebhook(id: string): Promise<{ id: string; deleted: boolean }> {
  return request(`/v1/webhooks/${id}`, { method: "DELETE" });
}

export async function rotateWebhookSecret(id: string): Promise<{ id: string; secret: string }> {
  return request(`/v1/webhooks/${id}/rotate-secret`, { method: "POST" });
}

/** Signing secret for one-off callback_url webhooks (per user; login only). */
export async function getCallbackSecret(): Promise<{ secret: string }> {
  return request("/v1/webhooks/callback-secret");
}

export async function listWebhookDeliveries(
  limit = 50
): Promise<{ deliveries: WebhookDelivery[]; count: number }> {
  return request(`/v1/webhook-deliveries?limit=${limit}`);
}

// ── Speaker Registry ──

export interface SpeakerRegistry {
  id: string;
  org_id: string;
  display_name: string;
  canonical_name: string | null;
  role: string | null;
  company: string | null;
  email: string | null;
  phone: string | null;
  notes: string | null;
  session_count: number;
  first_seen_at: string | null;
  last_seen_at: string | null;
  avg_stress: number | null;
  avg_engagement: number | null;
  avg_rapport: number | null;
}

export interface SpeakerAppearance {
  session_id: string;
  session_title: string;
  speaker_label: string;
  created_at: string;
  avg_stress: number | null;
  avg_engagement: number | null;
  avg_rapport: number | null;
  filler_rate: number | null;
  buying_signals: number | null;
  objections: number | null;
}

export interface TeamMember {
  registry_id: string;
  display_name: string;
  role: string | null;
  company: string | null;
  session_count: number;
  avg_stress: number | null;
  avg_engagement: number | null;
  avg_rapport: number | null;
  last_seen_at: string | null;
}

export async function listSpeakers(params?: {
  limit?: number;
  offset?: number;
  sort_by?: string;
  search?: string;
}): Promise<{ speakers: SpeakerRegistry[]; total: number; limit: number; offset: number }> {
  const search = new URLSearchParams();
  if (params?.limit) search.set("limit", String(params.limit));
  if (params?.offset) search.set("offset", String(params.offset));
  if (params?.sort_by) search.set("sort_by", params.sort_by);
  if (params?.search) search.set("search", params.search);
  const qs = search.toString();
  return request(`/speakers${qs ? `?${qs}` : ""}`);
}

export async function getSpeakerProfile(id: string): Promise<{
  speaker: SpeakerRegistry;
  appearances: SpeakerAppearance[];
}> {
  return request(`/speakers/${id}`);
}

export async function updateSpeaker(
  id: string,
  data: Partial<Pick<SpeakerRegistry, "display_name" | "canonical_name" | "role" | "company" | "email" | "phone" | "notes">>
): Promise<{ updated: SpeakerRegistry }> {
  return request(`/speakers/${id}`, { method: "PUT", body: JSON.stringify(data) });
}

export async function mergeSpeakers(
  targetId: string,
  sourceId: string
): Promise<{ merged: boolean; retained_id: string }> {
  return request(`/speakers/${targetId}/merge`, {
    method: "POST",
    body: JSON.stringify({ source_id: sourceId }),
  });
}

export async function identifySpeaker(
  sessionId: string,
  data: { speaker_label: string; registry_id?: string; display_name?: string }
): Promise<{ registry_id: string; created: boolean }> {
  return request(`/sessions/${sessionId}/identify-speaker`, {
    method: "POST",
    body: JSON.stringify(data),
  });
}

export async function getTeamDashboard(days?: number): Promise<{
  team: TeamMember[];
  period_days: number;
}> {
  const qs = days ? `?days=${days}` : "";
  return request(`/team${qs}`);
}

export interface SpeakerCompareResult {
  speaker_a: { info: { display_name: string; role: string | null }; metrics: Record<string, number | null> };
  speaker_b: { info: { display_name: string; role: string | null }; metrics: Record<string, number | null> };
  period_days: number;
}

export async function compareSpeakers(
  speakerA: string,
  speakerB: string
): Promise<SpeakerCompareResult> {
  return request(`/team/compare?speaker_a=${speakerA}&speaker_b=${speakerB}`);
}

export async function globalChat(data: {
  question: string;
  history?: { role: "user" | "assistant"; content: string }[];
}): Promise<{
  answer: string;
  sources?: { type: string; text: string; similarity: number }[];
}> {
  return request("/chat/global", { method: "POST", body: JSON.stringify(data) });
}
