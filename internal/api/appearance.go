package api

import (
	"errors"
	"net/http"
	"strings"

	"github.com/neiam00/retruco-backend/internal/game"
	"github.com/neiam00/retruco-backend/internal/store"
)

type appearanceResponse struct {
	Appearance     *store.Appearance `json:"appearance"`
	SeatAppearance *store.Appearance `json:"seatAppearance,omitempty"`
}

type appearanceInput struct {
	Base    *int `json:"base"`
	Hair    *int `json:"hair"`
	Hat     *int `json:"hat"`
	Glasses *int `json:"glasses"`
	Skin    *int `json:"skin"`
	Shirt   *int `json:"shirt"`
}

func (a appearanceInput) selection() (store.Appearance, bool) {
	if a.Base == nil || a.Hair == nil || a.Hat == nil || a.Glasses == nil || a.Skin == nil || a.Shirt == nil {
		return store.Appearance{}, false
	}
	value := store.Appearance{Base: *a.Base, Hair: *a.Hair, Hat: *a.Hat, Glasses: *a.Glasses, Skin: *a.Skin, Shirt: *a.Shirt}
	return value, value.Valid()
}

func (s *Server) profileAppearance(w http.ResponseWriter, r *http.Request) {
	user, ok := s.requireUser(w, r)
	if !ok {
		return
	}
	appearance, err := s.store.Appearance(r.Context(), user.ID)
	if err != nil {
		s.internalError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, appearanceResponse{Appearance: appearance})
}

func (s *Server) saveProfileAppearance(w http.ResponseWriter, r *http.Request) {
	user, ok := s.requireUser(w, r)
	if !ok {
		return
	}
	var input struct {
		Appearance appearanceInput `json:"appearance"`
		Code       string          `json:"code"`
	}
	err := decode(r, &input)
	appearance, ok := input.Appearance.selection()
	if err != nil || !ok {
		fail(w, http.StatusBadRequest, "Elige opciones válidas para tu personaje.")
		return
	}
	result := appearanceResponse{Appearance: &appearance}
	if input.Code == "" {
		if err := s.store.SaveAppearance(r.Context(), user.ID, appearance); err != nil {
			s.internalError(w, err)
			return
		}
	} else {
		code := strings.ToUpper(strings.TrimSpace(input.Code))
		err := s.host.UpdateLobbyAppearance(r.Context(), code, user.ID, appearance)
		if errors.Is(err, game.ErrLobbyAppearanceUnavailable) || errors.Is(err, store.ErrMatchNotFound) {
			fail(w, http.StatusConflict, game.ErrLobbyAppearanceUnavailable.Error())
			return
		}
		if err != nil {
			s.internalError(w, err)
			return
		}
		result.SeatAppearance = &appearance
	}
	writeJSON(w, http.StatusOK, result)
}
