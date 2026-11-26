package api_test

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/cookiejar"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/coder/websocket/wsjson"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/neiam00/retruco-backend/internal/api"
	"github.com/neiam00/retruco-backend/internal/game"
	"github.com/neiam00/retruco-backend/internal/store"
	"github.com/neiam00/retruco-backend/rules"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Run against a disposable database with migrations already applied:
// DATABASE_TEST_URL=... go test ./internal/api -run TestAccountAndMatchPersistence
func TestAccountAndMatchPersistence(t *testing.T) {
	databaseURL := os.Getenv("DATABASE_TEST_URL")
	if databaseURL == "" {
		t.Skip("DATABASE_TEST_URL is required for the PostgreSQL integration test")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	defer cancel()
	pool, err := pgxpool.New(ctx, databaseURL)
	require.NoError(t, err)
	defer pool.Close()
	require.NoError(t, pool.Ping(ctx))

	repository := store.New(pool)
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	host := game.New(repository, log)
	const origin = "http://local.retruco.test"
	server, err := api.New(ctx, api.Config{
		// This scenario verifies persistence across registration and immediate
		// login; the dedicated admission tests own password duty-cycle behavior.
		PasswordWorkDutyPercent: 100,
		Origins:                 []string{origin},
		Turnstile: api.TurnstileConfig{
			SiteKey: "integration-site-key", SecretKey: "integration-secret",
			Client: &http.Client{Transport: turnstileTransport(func(request *http.Request) (*http.Response, error) {
				require.NoError(t, request.ParseForm())
				action := "register"
				if request.Form.Get("response") == "login-token" {
					action = "login"
				} else {
					require.Equal(t, "integration-token", request.Form.Get("response"))
				}
				response := fmt.Sprintf(`{"success":true,"hostname":"local.retruco.test","action":%q}`, action)
				return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(response))}, nil
			})},
		},
	}, repository, host, log)
	require.NoError(t, err)
	httpServer := httptest.NewServer(server.Handler())
	defer httpServer.Close()

	newClient := func() *http.Client {
		jar, jarErr := cookiejar.New(nil)
		require.NoError(t, jarErr)
		return &http.Client{Jar: jar, Timeout: 5 * time.Second}
	}
	request := func(client *http.Client, method, path string, body any, target any) int {
		payload, marshalErr := json.Marshal(body)
		require.NoError(t, marshalErr)
		// #nosec G704 -- The destination is this test's httptest server; all paths are test literals.
		req, requestErr := http.NewRequestWithContext(ctx, method, httpServer.URL+path, bytes.NewReader(payload))
		require.NoError(t, requestErr)
		req.Header.Set("Origin", origin)
		req.Header.Set("Content-Type", "application/json")
		// #nosec G704 -- Requests only target the local httptest server created above.
		response, doErr := client.Do(req)
		require.NoError(t, doErr)
		defer func() { _ = response.Body.Close() }()
		if target != nil {
			require.NoError(t, json.NewDecoder(response.Body).Decode(target))
		}
		return response.StatusCode
	}

	first := newClient()
	const wardrobe = "/api/profile/appearance"
	type appearanceReply struct {
		Appearance     *store.Appearance `json:"appearance"`
		SeatAppearance *store.Appearance `json:"seatAppearance"`
	}
	var preferred appearanceReply
	require.Equal(t, http.StatusUnauthorized, request(first, http.MethodGet, wardrobe, nil, nil))
	require.Equal(t, http.StatusOK, request(first, http.MethodPost, "/api/guest", map[string]string{"name": "Primer invitado"}, nil))
	require.Equal(t, http.StatusOK, request(first, http.MethodGet, wardrobe, nil, &preferred))
	assert.Nil(t, preferred.Appearance)
	guestAppearance := store.Appearance{Base: 2, Hair: 4, Hat: 1, Glasses: 2, Skin: 5, Shirt: 7}
	require.Equal(t, http.StatusOK, request(first, http.MethodPost, wardrobe, map[string]any{"appearance": guestAppearance}, &preferred))
	assert.Equal(t, &guestAppearance, preferred.Appearance)
	username := "test_" + strings.ToLower(rand.Text()[:12])
	credentials := map[string]string{"username": username, "password": "local-test-password-123"}
	var account store.User
	registration := map[string]string{"username": username, "password": credentials["password"], "turnstileToken": "integration-token"}
	require.Equal(t, http.StatusOK, request(first, http.MethodPost, "/api/register", registration, &account))
	assert.True(t, account.Registered)
	require.Equal(t, http.StatusOK, request(first, http.MethodGet, wardrobe, nil, &preferred))
	assert.Equal(t, &guestAppearance, preferred.Appearance, "registration inherits the authenticated guest wardrobe")
	var storedHash string
	require.NoError(t, pool.QueryRow(ctx, `SELECT password_hash FROM users WHERE id=$1`, account.ID).Scan(&storedHash))
	assert.NotEqual(t, credentials["password"], storedHash)
	assert.True(t, strings.HasPrefix(storedHash, "$2a$") || strings.HasPrefix(storedHash, "$2b$"))

	var created struct {
		Code string `json:"code"`
	}
	require.Equal(t, http.StatusCreated, request(first, http.MethodPost, "/api/matches", map[string]any{
		"private": true,
		"config":  rules.Config{Players: 2, Target: 12, FlorRequired: true},
	}, &created))
	matchPath := "/api/matches/" + created.Code
	var waiting game.Snapshot
	require.Equal(t, http.StatusOK, request(first, http.MethodGet, matchPath, nil, &waiting))
	assert.Equal(t, &guestAppearance, waiting.Seats[0].Appearance)
	updatedAppearance := store.Appearance{Base: 1, Hair: 3, Hat: 0, Glasses: 0, Skin: 2, Shirt: 4}
	edit := func(appearance store.Appearance) map[string]any {
		return map[string]any{"appearance": appearance, "code": created.Code}
	}
	require.Equal(t, http.StatusOK, request(first, http.MethodPost, wardrobe, edit(updatedAppearance), &preferred))
	assert.Equal(t, &updatedAppearance, preferred.SeatAppearance)
	invalid := updatedAppearance
	invalid.Hat = 4
	require.Equal(t, http.StatusBadRequest, request(first, http.MethodPost, wardrobe, edit(invalid), nil))
	withNull := map[string]any{"base": nil, "hair": 0, "hat": 0, "glasses": 0, "skin": 0, "shirt": 0}
	require.Equal(t, http.StatusBadRequest, request(first, http.MethodPost, wardrobe, map[string]any{"appearance": withNull, "code": created.Code}, nil))

	second := newClient()
	require.Equal(t, http.StatusOK, request(second, http.MethodPost, "/api/guest", map[string]string{"name": "Invitado de prueba"}, nil))
	require.Equal(t, http.StatusConflict, request(second, http.MethodPost, wardrobe, edit(guestAppearance), nil))
	require.Equal(t, http.StatusOK, request(second, http.MethodPost, wardrobe, map[string]any{"appearance": updatedAppearance}, nil))
	require.Equal(t, http.StatusOK, request(second, http.MethodPost, matchPath+"/join", struct{}{}, nil))
	require.Equal(t, http.StatusConflict, request(first, http.MethodPost, wardrobe, edit(guestAppearance), nil))
	require.Equal(t, http.StatusOK, request(first, http.MethodGet, wardrobe, nil, &preferred))
	assert.Equal(t, &updatedAppearance, preferred.Appearance, "rejected seat edit must leave profile untouched")
	var savedMatch game.Match
	require.NoError(t, pool.QueryRow(ctx, `SELECT payload FROM matches WHERE code=$1`, created.Code).Scan(&savedMatch))
	require.NotNil(t, savedMatch.State)
	assert.Equal(t, &updatedAppearance, savedMatch.Seats[0].Appearance)
	assert.Equal(t, &updatedAppearance, savedMatch.Seats[1].Appearance, "explicit matching appearances are allowed")

	// Voice authorizes speaking from room membership, not client-provided SDP.
	spectator := newClient()
	var listener store.User
	require.Equal(t, http.StatusOK, request(spectator, http.MethodPost, "/api/guest", map[string]string{"name": "Oyente"}, &listener))
	type voiceSeat struct {
		ID       string `json:"id"`
		CanSpeak bool   `json:"canSpeak"`
		Seat     *int   `json:"seat"`
		UserID   string `json:"userID"`
	}
	joinVoice := func(client *http.Client, code string, canSpeak bool, seat *int, userID string) *websocket.Conn {
		conn, _, dialErr := websocket.Dial(ctx, "ws"+strings.TrimPrefix(httpServer.URL, "http")+"/api/matches/"+code+"/voice", &websocket.DialOptions{
			HTTPClient: client, HTTPHeader: http.Header{"Origin": []string{origin}},
		})
		require.NoError(t, dialErr)
		t.Cleanup(func() { _ = conn.CloseNow() })
		var welcome struct {
			Type string    `json:"type"`
			Self voiceSeat `json:"self"`
		}
		require.NoError(t, wsjson.Read(ctx, conn, &welcome))
		require.Equal(t, "welcome", welcome.Type)
		require.NotEmpty(t, welcome.Self.ID)
		assert.Equal(t, canSpeak, welcome.Self.CanSpeak)
		assert.Equal(t, seat, welcome.Self.Seat)
		assert.Equal(t, userID, welcome.Self.UserID)
		return conn
	}
	playerVoice := joinVoice(first, created.Code, true, new(0), account.ID)
	listenerVoice := joinVoice(spectator, created.Code, false, nil, "")
	var openRoom struct {
		Code string `json:"code"`
	}
	require.Equal(t, http.StatusCreated, request(second, http.MethodPost, "/api/matches", map[string]any{
		"private": true,
		"config":  rules.Config{Players: 2, Target: 12},
		"options": game.RoomOptions{SpectatorsCanSpeak: true},
	}, &openRoom))
	speakerVoice := joinVoice(spectator, openRoom.Code, true, nil, "")
	require.Equal(t, http.StatusOK, request(spectator, http.MethodPost, "/api/matches/"+openRoom.Code+"/join", struct{}{}, nil))
	var roster struct {
		Type  string      `json:"type"`
		Peers []voiceSeat `json:"peers"`
	}
	require.NoError(t, wsjson.Read(ctx, speakerVoice, &roster))
	require.Equal(t, "peers", roster.Type, "a seat change keeps an already-authorized voice connection open")
	require.Len(t, roster.Peers, 1)
	assert.Equal(t, new(1), roster.Peers[0].Seat)
	assert.Equal(t, listener.ID, roster.Peers[0].UserID)
	require.NoError(t, playerVoice.CloseNow())
	require.NoError(t, listenerVoice.CloseNow())
	require.NoError(t, speakerVoice.CloseNow())

	// CPU seats are persisted without inserting fake users into membership rows.
	var cpuRoom struct {
		Code string `json:"code"`
	}
	require.Equal(t, http.StatusCreated, request(second, http.MethodPost, "/api/matches", map[string]any{
		"private": true,
		"config":  rules.Config{Players: 2, Target: 12},
		"options": game.RoomOptions{CPUSeats: []int{1}},
	}, &cpuRoom))
	cpuConnection, _, err := websocket.Dial(ctx, "ws"+strings.TrimPrefix(httpServer.URL, "http")+"/api/matches/"+cpuRoom.Code+"/ws", &websocket.DialOptions{
		HTTPClient: second, HTTPHeader: http.Header{"Origin": []string{origin}},
	})
	require.NoError(t, err)
	defer func() { _ = cpuConnection.CloseNow() }()
	type cpuSnapshot struct {
		Type string        `json:"type"`
		Data game.Snapshot `json:"data"`
		CPU  game.CPUWork  `json:"cpu"`
	}
	var botMessage cpuSnapshot
	require.NoError(t, wsjson.Read(ctx, cpuConnection, &botMessage))
	require.True(t, botMessage.CPU.Controlled)
	require.Len(t, botMessage.Data.Seats, 2)
	assert.True(t, botMessage.Data.Seats[1].CPU)
	for move := 0; move < 5 && botMessage.CPU.View == nil; move++ {
		require.NotEmpty(t, botMessage.Data.State.Legal)
		revision := botMessage.Data.State.Revision
		require.NoError(t, wsjson.Write(ctx, cpuConnection, map[string]any{"input": game.Input{
			ID: fmt.Sprintf("human-before-cpu-%d", move), Revision: revision,
			Command: botMessage.Data.State.Legal[0],
		}}))
		for {
			require.NoError(t, wsjson.Read(ctx, cpuConnection, &botMessage))
			require.Equal(t, "snapshot", botMessage.Type)
			if botMessage.Data.State.Revision > revision {
				break
			}
		}
	}
	require.NotNil(t, botMessage.CPU.View)
	revision := botMessage.CPU.View.Revision
	require.NoError(t, wsjson.Write(ctx, cpuConnection, map[string]any{"input": game.Input{
		ID: "browser-cpu-move", Revision: revision, CPUSeat: &botMessage.CPU.Seat,
		Command: botMessage.CPU.View.Legal[0],
	}}))
	for {
		require.NoError(t, wsjson.Read(ctx, cpuConnection, &botMessage))
		require.Equal(t, "snapshot", botMessage.Type)
		if botMessage.Data.State.Revision > revision {
			break
		}
	}
	assert.Equal(t, revision+1, botMessage.Data.State.Revision)
	watcherConnection, _, err := websocket.Dial(ctx, "ws"+strings.TrimPrefix(httpServer.URL, "http")+"/api/matches/"+cpuRoom.Code+"/ws", &websocket.DialOptions{
		HTTPClient: spectator, HTTPHeader: http.Header{"Origin": []string{origin}},
	})
	require.NoError(t, err)
	defer func() { _ = watcherConnection.CloseNow() }()
	var watched cpuSnapshot
	require.NoError(t, wsjson.Read(ctx, watcherConnection, &watched))
	assert.False(t, watched.CPU.Controlled)
	assert.Nil(t, watched.CPU.View)

	connection, _, err := websocket.Dial(ctx, "ws"+strings.TrimPrefix(httpServer.URL, "http")+"/api/matches/"+created.Code+"/ws", &websocket.DialOptions{
		HTTPClient: first,
		HTTPHeader: http.Header{"Origin": []string{origin}},
	})
	require.NoError(t, err)
	defer func() { _ = connection.CloseNow() }()
	var initial struct {
		Type string        `json:"type"`
		Data game.Snapshot `json:"data"`
	}
	require.NoError(t, wsjson.Read(ctx, connection, &initial))
	require.NotNil(t, initial.Data.State)
	require.NoError(t, wsjson.Write(ctx, connection, map[string]any{"input": game.Input{
		ID: "leave-test", Revision: initial.Data.State.Revision, Command: rules.Command{Type: "leave"},
	}}))
	var finished struct {
		Data game.Snapshot `json:"data"`
	}
	require.NoError(t, wsjson.Read(ctx, connection, &finished))
	require.NotNil(t, finished.Data.State)
	assert.Equal(t, rules.MatchOver, finished.Data.State.Phase)
	assert.Equal(t, 1, finished.Data.State.Winner)

	// A different cookie jar simulates signing in on another device.
	third := newClient()
	var loggedIn store.User
	credentials["turnstileToken"] = "login-token"
	require.Equal(t, http.StatusOK, request(third, http.MethodPost, "/api/login", credentials, &loggedIn))
	assert.Equal(t, account.ID, loggedIn.ID)
	var history []store.HistoryEntry
	require.Equal(t, http.StatusOK, request(third, http.MethodGet, "/api/history", nil, &history))
	require.Len(t, history, 1)
	assert.Equal(t, created.Code, history[0].Code)
	assert.True(t, history[0].Finished)
	assert.Equal(t, 1, history[0].Winner)

	require.Equal(t, http.StatusOK, request(third, http.MethodPost, "/api/logout", struct{}{}, nil))
	assert.Equal(t, http.StatusUnauthorized, request(third, http.MethodGet, "/api/history", nil, nil))

	// This socket still holds the guest's original cookie after HTTP logout.
	// Its previously warmed cache entry must not authorize another game action.
	require.Equal(t, http.StatusOK, request(second, http.MethodPost, "/api/logout", struct{}{}, nil))
	err = wsjson.Write(ctx, cpuConnection, map[string]any{"input": game.Input{ID: "after-logout", Chat: "must not be saved"}})
	if err == nil {
		for {
			var message cpuSnapshot
			err = wsjson.Read(ctx, cpuConnection, &message)
			if err != nil {
				break
			}
		}
	}
	require.Error(t, err, "the authenticated socket must close after revocation")
	view, err := host.Snapshot(cpuRoom.Code, "spectator", 0)
	require.NoError(t, err)
	assert.Empty(t, view.Chat, "logout must reject the action before persisting it")

	attack, err := http.NewRequestWithContext(ctx, http.MethodPost, httpServer.URL+"/api/guest", strings.NewReader(`{"name":"untrusted"}`))
	require.NoError(t, err)
	attack.Header.Set("Origin", "https://untrusted.example")
	attack.Header.Set("Content-Type", "application/json")
	response, err := first.Do(attack)
	require.NoError(t, err)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusForbidden, response.StatusCode)
}
