package store

import (
	"context"

	"github.com/jackc/pgx/v5"
)

// Appearance stores the stable catalog selections shared by the wardrobe and match UI.
type Appearance struct {
	Base    int `json:"base"`
	Hair    int `json:"hair"`
	Hat     int `json:"hat"`
	Glasses int `json:"glasses"`
	Skin    int `json:"skin"`
	Shirt   int `json:"shirt"`
}

func (a Appearance) Valid() bool {
	return a.Base >= 0 && a.Base <= 3 && a.Hair >= 0 && a.Hair <= 4 &&
		a.Hat >= 0 && a.Hat <= 3 && a.Glasses >= 0 && a.Glasses <= 2 &&
		a.Skin >= 0 && a.Skin <= 5 && a.Shirt >= 0 && a.Shirt <= 7
}

func (p *Postgres) Appearance(ctx context.Context, userID string) (*Appearance, error) {
	var appearance *Appearance
	err := p.pool.QueryRow(ctx, `SELECT appearance FROM users WHERE id=$1`, userID).Scan(&appearance)
	return appearance, err
}

func (p *Postgres) SaveAppearance(ctx context.Context, userID string, appearance Appearance) error {
	return saveAppearance(ctx, p.pool, userID, appearance)
}

func saveAppearance(ctx context.Context, db interface {
	QueryRow(context.Context, string, ...any) pgx.Row
}, userID string, appearance Appearance) error {
	var id string
	return db.QueryRow(ctx, `UPDATE users SET appearance=$2 WHERE id=$1 RETURNING id`, userID, appearance).Scan(&id)
}

// SaveLobbyAppearance makes a waiting seat's effective look and its owner's
// preference durable together. A started match or a vacated seat cannot be edited.
func (p *Postgres) SaveLobbyAppearance(ctx context.Context, code string, payload []byte, userID string, appearance Appearance) error {
	write, err := splitMatch(payload)
	if err != nil {
		return err
	}
	tx, err := p.pool.Begin(ctx)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback(ctx) }()
	result, err := tx.Exec(ctx, `UPDATE matches SET payload=$2, chat=$3, canto_history=$4, updated_at=now()
		WHERE code=$1 AND NOT finished AND COALESCE(payload->'State', 'null'::jsonb)='null'::jsonb
		AND payload->'Seats' @> jsonb_build_array(jsonb_build_object('id',$5::text))`,
		code, write.Payload, nullableJSON(write.Chat), nullableJSON(write.CantoHistory), userID)
	if err != nil {
		return err
	}
	if result.RowsAffected() == 0 {
		return ErrMatchNotFound
	}
	if err := saveAppearance(ctx, tx, userID, appearance); err != nil {
		return err
	}
	return tx.Commit(ctx)
}
