ALTER TABLE "feed_requests" ADD COLUMN "as_of" timestamp with time zone;--> statement-breakpoint
ALTER TABLE "feed_requests" ADD COLUMN "counters_as_of" timestamp with time zone;--> statement-breakpoint
ALTER TABLE "users" ADD COLUMN "seeded_items" bigint[];--> statement-breakpoint
ALTER TABLE "users" ADD COLUMN "seeded_at" timestamp with time zone;