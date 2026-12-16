CREATE TABLE "article_vectors" (
	"article_id" bigint PRIMARY KEY NOT NULL,
	"model_version" text NOT NULL,
	"item_vec" "bytea" NOT NULL,
	"ranker_vec" "bytea" NOT NULL,
	"text_emb" "bytea" NOT NULL
);
--> statement-breakpoint
CREATE TABLE "articles" (
	"id" bigserial PRIMARY KEY NOT NULL,
	"feed_id" integer,
	"url" text NOT NULL,
	"url_hash" text NOT NULL,
	"title" text NOT NULL,
	"summary" text DEFAULT '' NOT NULL,
	"published_at" timestamp with time zone,
	"first_ingested_at" timestamp with time zone DEFAULT now() NOT NULL,
	"category" text,
	"subcategory" text,
	"category_conf" real,
	"dup_of" bigint,
	"expires_at" timestamp with time zone NOT NULL,
	CONSTRAINT "articles_url_unique" UNIQUE("url")
);
--> statement-breakpoint
CREATE TABLE "device_codes" (
	"code" text PRIMARY KEY NOT NULL,
	"user_id" uuid NOT NULL,
	"expires_at" timestamp with time zone NOT NULL
);
--> statement-breakpoint
CREATE TABLE "events" (
	"id" uuid PRIMARY KEY NOT NULL,
	"user_id" uuid NOT NULL,
	"request_id" uuid,
	"article_id" bigint,
	"type" text NOT NULL,
	"at" timestamp with time zone DEFAULT now() NOT NULL,
	"client_at" timestamp with time zone,
	"value" real,
	"position" integer,
	CONSTRAINT "events_type_check" CHECK ("events"."type" IN ('view', 'click', 'not_interested', 'return'))
);
--> statement-breakpoint
CREATE TABLE "feed_items" (
	"request_id" uuid NOT NULL,
	"position" integer NOT NULL,
	"article_id" bigint NOT NULL,
	"source" text NOT NULL,
	"score" real,
	"p_click" real,
	"explore" boolean DEFAULT false NOT NULL,
	"explore_prob" real,
	"features" jsonb,
	CONSTRAINT "feed_items_request_id_position_pk" PRIMARY KEY("request_id","position")
);
--> statement-breakpoint
CREATE TABLE "feed_requests" (
	"id" uuid PRIMARY KEY NOT NULL,
	"user_id" uuid NOT NULL,
	"at" timestamp with time zone DEFAULT now() NOT NULL,
	"mode" text NOT NULL,
	"model_version" text,
	"timings" jsonb,
	"fallback" boolean DEFAULT false NOT NULL,
	"pool_size" integer,
	"n_candidates" integer
);
--> statement-breakpoint
CREATE TABLE "feeds" (
	"id" serial PRIMARY KEY NOT NULL,
	"name" text NOT NULL,
	"url" text NOT NULL,
	"topic_hint" text,
	"terms_url" text,
	"enabled" boolean DEFAULT false NOT NULL,
	"top_stories" boolean DEFAULT false NOT NULL,
	"etag" text,
	"last_modified" text,
	"last_ok_at" timestamp with time zone,
	"last_error" text,
	"articles_total" integer DEFAULT 0 NOT NULL,
	CONSTRAINT "feeds_url_unique" UNIQUE("url")
);
--> statement-breakpoint
CREATE TABLE "model_versions" (
	"version" text PRIMARY KEY NOT NULL,
	"created_at" timestamp with time zone DEFAULT now() NOT NULL,
	"active" boolean DEFAULT false NOT NULL,
	"metrics" jsonb
);
--> statement-breakpoint
CREATE TABLE "skew_checks" (
	"id" serial PRIMARY KEY NOT NULL,
	"at" timestamp with time zone DEFAULT now() NOT NULL,
	"n_values" integer NOT NULL,
	"max_abs_diff" real,
	"pass_rate" real,
	"ok" boolean NOT NULL,
	"details" jsonb
);
--> statement-breakpoint
CREATE TABLE "users" (
	"id" uuid PRIMARY KEY DEFAULT gen_random_uuid() NOT NULL,
	"created_at" timestamp with time zone DEFAULT now() NOT NULL,
	"consent_version" text,
	"consented_at" timestamp with time zone,
	"age_confirmed" boolean DEFAULT false NOT NULL,
	"topics" text[] DEFAULT '{}'::text[] NOT NULL,
	"is_demo" boolean DEFAULT false NOT NULL,
	"is_admin" boolean DEFAULT false NOT NULL,
	"deleted_at" timestamp with time zone
);
--> statement-breakpoint
ALTER TABLE "article_vectors" ADD CONSTRAINT "article_vectors_article_id_articles_id_fk" FOREIGN KEY ("article_id") REFERENCES "public"."articles"("id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "articles" ADD CONSTRAINT "articles_feed_id_feeds_id_fk" FOREIGN KEY ("feed_id") REFERENCES "public"."feeds"("id") ON DELETE no action ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "device_codes" ADD CONSTRAINT "device_codes_user_id_users_id_fk" FOREIGN KEY ("user_id") REFERENCES "public"."users"("id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "events" ADD CONSTRAINT "events_user_id_users_id_fk" FOREIGN KEY ("user_id") REFERENCES "public"."users"("id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "feed_items" ADD CONSTRAINT "feed_items_request_id_feed_requests_id_fk" FOREIGN KEY ("request_id") REFERENCES "public"."feed_requests"("id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "feed_items" ADD CONSTRAINT "feed_items_article_id_articles_id_fk" FOREIGN KEY ("article_id") REFERENCES "public"."articles"("id") ON DELETE no action ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "feed_requests" ADD CONSTRAINT "feed_requests_user_id_users_id_fk" FOREIGN KEY ("user_id") REFERENCES "public"."users"("id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
CREATE INDEX "articles_expires_at_idx" ON "articles" USING btree ("expires_at");--> statement-breakpoint
CREATE INDEX "articles_url_hash_idx" ON "articles" USING btree ("url_hash");--> statement-breakpoint
CREATE INDEX "events_user_at_idx" ON "events" USING btree ("user_id","at");--> statement-breakpoint
CREATE INDEX "events_request_idx" ON "events" USING btree ("request_id");--> statement-breakpoint
CREATE INDEX "feed_items_article_idx" ON "feed_items" USING btree ("article_id");--> statement-breakpoint
CREATE INDEX "feed_requests_user_at_idx" ON "feed_requests" USING btree ("user_id","at");