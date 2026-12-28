CREATE TABLE "deleted_event_counts" (
	"article_id" bigint NOT NULL,
	"type" text NOT NULL,
	"at" timestamp with time zone NOT NULL,
	"n" integer NOT NULL,
	CONSTRAINT "deleted_event_counts_article_id_type_at_pk" PRIMARY KEY("article_id","type","at"),
	CONSTRAINT "deleted_event_counts_type_check" CHECK ("deleted_event_counts"."type" IN ('view', 'click'))
);
