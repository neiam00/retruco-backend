-- +goose Up
ALTER TABLE users ADD COLUMN appearance jsonb;

-- +goose Down
ALTER TABLE users DROP COLUMN appearance;
