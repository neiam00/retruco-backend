package game

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math/big"
	"strings"
	"sync"
	"time"

	"github.com/neiam00/retruco-backend/cpu/learning"
	"github.com/neiam00/retruco-backend/internal/store"
	"github.com/neiam00/retruco-backend/rules"
)

// Repository implementations must support concurrent calls for different rooms.
type Repository interface {
	CreateMatch(context.Context, string, []byte, []string) error
	// SaveMatch adds supplied members; nil preserves all existing memberships.
	SaveMatch(context.Context, string, []byte, bool, []string) error
	DeleteLobby(context.Context, string) error
	ActiveMatches(context.Context) ([][]byte, error)
	Appearance(context.Context, string) (*store.Appearance, error)
	SaveLobbyAppearance(context.Context, string, []byte, string, store.Appearance) error
}

type Seat struct {
	ID         string            `json:"id"`
	Name       string            `json:"name"`
	CPU        bool              `json:"cpu,omitempty"`
	Appearance *store.Appearance `json:"appearance,omitempty"`
}

type Chat struct {
	ID        uint64 `json:"id"`
	Name      string `json:"name"`
	Text      string `json:"text"`
	Spectator bool   `json:"spectator"`
}

type Signal struct {
	ID      uint64  `json:"id"`
	Seat    int     `json:"seat"`
	Kind    string  `json:"kind"`
	Visible [4]bool `json:"-"`
}

type GameEvent struct {
	ID    uint64      `json:"id"`
	Hand  int         `json:"hand"`
	Event rules.Event `json:"event"`
}

// RoomOptions contains social and hosting choices, separate from game rules.
type RoomOptions struct {
	SpectatorsCanSpeak bool  `json:"spectatorsCanSpeak"`
	CPUSeats           []int `json:"cpuSeats,omitempty"`
}

type Match struct {
	CreatorID          string
	CreatorName        string
	Options            RoomOptions
	Code               string
	RecordCode         string `json:",omitempty"`
	GameNumber         int
	RematchVotes       []int
	Private            bool
	Config             rules.Config
	Seats              []Seat
	State              *rules.State
	Deadline           time.Time
	Chat               []Chat
	Sequence           uint64
	Recent             map[string]uint64
	Signals            []Signal `json:"-"`
	StoredSignals      []persistedSignal
	CPUCommunication   learning.Communication
	CPUHistoryComplete bool
	CPUMemoryVersion   int
	CPUMemory          learning.MemoryJournal
	CPUVisibleSignals  [4][]learning.Signal
	LastActivity       time.Time
	Expired            bool
	Events             []GameEvent
	CantoHistory       []GameEvent
	chatRevision       *historyRevision
	cantoRevision      *historyRevision
}

type Snapshot struct {
	GameNumber        int          `json:"gameNumber"`
	RematchVotes      []int        `json:"rematchVotes"`
	Paused            bool         `json:"paused"`
	ReconnectDeadline time.Time    `json:"reconnectDeadline"`
	Updating          bool         `json:"updating,omitempty"`
	CPUController     int          `json:"cpuController"`
	CPUPaused         bool         `json:"cpuPaused"`
	Options           RoomOptions  `json:"options"`
	Code              string       `json:"code"`
	Private           bool         `json:"private"`
	Config            rules.Config `json:"config"`
	Seats             []Seat       `json:"seats"`
	Seat              int          `json:"seat"`
	Perspective       int          `json:"perspective"`
	State             *rules.View  `json:"state,omitempty"`
	Deadline          time.Time    `json:"deadline"`
	ServerTime        time.Time    `json:"serverTime"`
	Chat              []Chat       `json:"chat"`
	Signals           []Signal     `json:"signals"`
	Sequence          uint64       `json:"sequence"`
	Events            []GameEvent  `json:"events"`
	CantoHistory      []GameEvent  `json:"cantoHistory"`
}

type Host struct {
	// mu protects only the registry, cached listings, capacity and listing
	// subscribers. Never hold it across database I/O or while locking a room.
	mu               sync.RWMutex
	rooms            map[string]*room
	listings         map[string]Listing
	reservations     map[string]bool
	active           int
	updating         bool
	deploymentMu     sync.Mutex
	listingListeners map[chan struct{}]bool
	listingJSON      string
	listingStream    listingStreamState
	repository       Repository
	log              *slog.Logger
}

func New(repository Repository, log *slog.Logger) *Host {
	return &Host{
		rooms:            make(map[string]*room),
		listings:         make(map[string]Listing),
		reservations:     make(map[string]bool),
		listingListeners: make(map[chan struct{}]bool),
		repository:       repository,
		log:              log,
	}
}

// Restore loads persisted rooms before the host starts serving requests.
func (h *Host) Restore(ctx context.Context) error {
	payloads, err := h.repository.ActiveMatches(ctx)
	if err != nil {
		return err
	}
	for _, payload := range payloads {
		var match Match
		if err := json.Unmarshal(payload, &match); err != nil {
			return err
		}
		for seat, player := range match.Seats {
			if player.ID != "" && (player.Appearance == nil || !player.Appearance.Valid()) {
				match.Seats[seat].Appearance = defaultAppearance(seat)
			}
		}
		if match.Recent == nil {
			match.Recent = map[string]uint64{}
		}
		if match.LastActivity.IsZero() {
			// Older snapshots predate activity timestamps.
			match.LastActivity = time.Now()
		}
		if match.CantoHistory == nil {
			// Older snapshots only retain recent events from their current hand.
			for _, event := range match.Events {
				if isCanto(event.Event) {
					match.CantoHistory = append(match.CantoHistory, event)
				}
			}
		}
		for _, stored := range match.StoredSignals {
			signal := stored.Value
			signal.Visible = stored.Visibility
			match.Signals = append(match.Signals, signal)
		}
		match.restoreFlorDeclarations()
		match.restoreCPUMemory()
		r := newRoom(&match)
		if match.State != nil && activeMatch(&match) {
			// Wait for a seated human before restarting any card/canto clock.
			r.recovering = true
			match.Deadline = time.Time{}
			r.deadline = time.Now().Add(restoreReconnectGrace)
		}
		h.mu.Lock()
		h.rooms[match.Code] = r
		if activeMatch(&match) {
			h.active++
		}
		h.updateListing(&match)
		h.mu.Unlock()
	}
	return nil
}

func randomInt(n int) (int, error) {
	value, err := rand.Int(rand.Reader, big.NewInt(int64(n)))
	if err != nil {
		return 0, err
	}
	return int(value.Int64()), nil
}

func shuffledDeck() ([]rules.Card, error) {
	deck := rules.Deck()
	for i := len(deck) - 1; i > 0; i-- {
		j, err := randomInt(i + 1)
		if err != nil {
			return nil, err
		}
		deck[i], deck[j] = deck[j], deck[i]
	}
	return deck, nil
}

func matchCode() (string, error) {
	var b strings.Builder
	for i := 0; i < 8; i++ {
		alphabet := "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
		if i >= 4 {
			alphabet = "0123456789"
		}
		if i == 4 {
			b.WriteByte('-')
		}
		index, err := randomInt(len(alphabet))
		if err != nil {
			return "", err
		}
		b.WriteByte(alphabet[index])
	}
	return b.String(), nil
}

func (h *Host) save(ctx context.Context, match *Match) error {
	return h.persist(ctx, match, false, nil)
}

// Memberships are historical: leaving never removes one, and rejoining is an
// idempotent addition in the store. Ordinary moves have no membership changes.
func addedHumanMembers(previous, next *Match) []string {
	var members []string
	for _, seat := range next.Seats {
		if seat.ID != "" && !seat.CPU && (previous == nil || seatOf(previous, seat.ID) < 0) {
			members = append(members, seat.ID)
		}
	}
	return members
}

func (h *Host) Create(ctx context.Context, user store.User, config rules.Config, private bool, options RoomOptions) (string, error) {
	if (config.Players != 2 && config.Players != 4) || (config.Target != 12 && config.Target != 24) {
		return "", fmt.Errorf("configuración inválida")
	}
	if err := validateCPUSeats(config.Players, options.CPUSeats); err != nil {
		return "", err
	}
	owner, err := h.humanSeat(ctx, user, 0)
	if err != nil {
		return "", err
	}
	options.CPUSeats = append([]int(nil), options.CPUSeats...)
	for range 10 {
		generated, err := matchCode()
		if err != nil {
			return "", err
		}
		match := &Match{
			CreatorID:    user.ID,
			CreatorName:  user.Name,
			Options:      options,
			Code:         generated,
			Private:      private,
			Config:       config,
			Seats:        make([]Seat, config.Players),
			Recent:       map[string]uint64{},
			Chat:         []Chat{},
			Sequence:     1,
			LastActivity: time.Now(),
		}
		match.Seats[0] = owner
		if len(options.CPUSeats) > 0 {
			for _, seat := range options.CPUSeats {
				match.Seats[seat] = Seat{
					ID:   fmt.Sprintf("cpu:%s:%d", generated, seat),
					Name: fmt.Sprintf("CPU %d", seat), CPU: true, Appearance: defaultAppearance(seat),
				}
			}
			if err := startWhenFull(match); err != nil {
				return "", err
			}
		}
		// Reserve capacity and the code before I/O, without exposing an
		// unpersisted room to joins, listings or timer processing.
		h.mu.Lock()
		if h.active+len(h.reservations) >= 1000 {
			h.mu.Unlock()
			return "", fmt.Errorf("no hay espacio para más mesas en este momento")
		}
		if h.rooms[generated] != nil || h.reservations[generated] {
			h.mu.Unlock()
			continue
		}
		h.reservations[generated] = true
		h.mu.Unlock()

		err = h.persist(ctx, match, true, addedHumanMembers(nil, match))
		h.mu.Lock()
		delete(h.reservations, generated)
		if err == nil {
			h.rooms[generated] = newRoom(match)
			h.active++
			h.updateListing(match)
			h.notifyListings()
		}
		h.mu.Unlock()
		if errors.Is(err, store.ErrMatchCodeInUse) {
			continue
		}
		if err != nil {
			return "", err
		}
		return generated, nil
	}
	return "", fmt.Errorf("no pudimos reservar un código de mesa. Inténtalo de nuevo")
}

// Join claims the requested seat atomically. A nil seat supports older clients
// by choosing the first vacancy; existing players retain their current seat.
func (h *Host) Join(ctx context.Context, code string, user store.User, requested *int) error {
	r := h.lockRoom(code)
	if r == nil {
		return fmt.Errorf("no encontramos esa mesa")
	}
	defer r.mu.Unlock()
	m := r.match
	for _, seat := range m.Seats {
		if seat.ID == user.ID {
			return nil
		}
	}
	if m.State != nil || occupiedSeats(m) >= m.Config.Players {
		return fmt.Errorf("la mesa está llena; puedes entrar a mirar")
	}
	next := clone(m)
	// Older persisted lobbies stored only occupied seats.
	for len(next.Seats) < next.Config.Players {
		next.Seats = append(next.Seats, Seat{})
	}
	chosen := -1
	if requested != nil {
		chosen = *requested
		if chosen < 0 || chosen >= next.Config.Players {
			return fmt.Errorf("ese puesto no existe")
		}
		if next.Seats[chosen].ID != "" {
			return fmt.Errorf("ese puesto ya está ocupado; elige otro")
		}
	} else {
		for seat, player := range next.Seats {
			if player.ID == "" {
				chosen = seat
				break
			}
		}
	}
	player, err := h.humanSeat(ctx, user, chosen)
	if err != nil {
		return err
	}
	next.Seats[chosen] = player
	if err := startWhenFull(next); err != nil {
		return err
	}
	next.Sequence++
	return h.commit(ctx, r, next)
}

func clone(m *Match) *Match {
	next := *m
	next.RematchVotes = append([]int(nil), m.RematchVotes...)
	next.Options.CPUSeats = append([]int(nil), m.Options.CPUSeats...)
	next.Seats = append([]Seat{}, m.Seats...)
	next.Signals = append([]Signal{}, m.Signals...)
	next.StoredSignals = append([]persistedSignal(nil), m.StoredSignals...)
	next.CPUCommunication.Signals = append([]learning.DeliveredSignal(nil), m.CPUCommunication.Signals...)
	next.CPUMemory = m.CPUMemory.Clone()
	for seat := range m.CPUVisibleSignals {
		next.CPUVisibleSignals[seat] = append([]learning.Signal(nil), m.CPUVisibleSignals[seat]...)
	}
	// Retained histories are immutable and copied only by their mutators.
	next.Recent = make(map[string]uint64, len(m.Recent))
	for key, value := range m.Recent {
		next.Recent[key] = value
	}
	return &next
}

func (h *Host) commit(ctx context.Context, r *room, next *Match) error {
	previous := r.match
	next.captureCPUMemory(-1)
	next.LastActivity = time.Now()
	create := recordCode(previous) != recordCode(next)
	members := addedHumanMembers(previous, next)
	before := previous
	if create {
		members = addedHumanMembers(nil, next)
		before = nil
	}
	if err := h.persist(ctx, next, create, members, before); err != nil {
		return err
	}
	r.match = next
	r.clearChangedSeatPoses(previous, next)
	if voiceAccessChanged(previous, next) {
		r.notifyVoiceAccess()
	}
	if previous.State != nil && next.State != nil && previous.State.Revision != next.State.Revision {
		r.recovering = false
	}
	r.updateRoomDeadline(next)
	r.selectCPUController(next)
	r.notify()
	if previous == nil || occupiedSeats(previous) != occupiedSeats(next) ||
		(previous.State == nil) != (next.State == nil) ||
		activeMatch(previous) != activeMatch(next) ||
		(next.State != nil && next.State.Phase == rules.MatchOver) {
		h.mu.Lock()
		if activeMatch(previous) && !activeMatch(next) {
			h.active--
		}
		if !activeMatch(previous) && activeMatch(next) {
			h.active++
		}
		h.updateListing(next)
		h.notifyListings()
		h.mu.Unlock()
	}
	return nil
}

// Caller holds r.mu. Notifications coalesce without blocking a game.
func (r *room) notify() {
	r.publications = [8]*Publication{}
	for channel := range r.listeners {
		select {
		case channel <- struct{}{}:
		default:
		}
	}
}

func seatOf(m *Match, userID string) int {
	if userID == "" {
		return -1
	}
	for seat, user := range m.Seats {
		if user.ID == userID {
			return seat
		}
	}
	return -1
}

func (h *Host) Snapshot(code, userID string, perspective int) (Snapshot, error) {
	r := h.lockRoom(code)
	if r == nil {
		return Snapshot{}, fmt.Errorf("no encontramos esa mesa")
	}
	defer r.mu.Unlock()
	return snapshotLocked(r, code, userID, perspective, h.Updating()), nil
}

// Caller holds r.mu. The returned snapshot owns its mutable view data.
func snapshotLocked(r *room, code, userID string, perspective int, updating bool) Snapshot {
	v := snapshotViewLocked(r, code, userID, perspective, updating)
	for seat, player := range v.Seats {
		if player.Appearance != nil {
			appearance := *player.Appearance
			v.Seats[seat].Appearance = &appearance
		}
	}
	v.Chat = append([]Chat{}, r.match.Chat...)
	v.Events = copyGameEvents(r.match.Events)
	v.CantoHistory = copyGameEvents(r.match.CantoHistory)
	return v
}

// Shared publications add immutable histories without allocating per audience.
func snapshotViewLocked(r *room, code, userID string, perspective int, updating bool) Snapshot {
	m := r.match
	seat := seatOf(m, userID)
	if seat >= 0 {
		perspective = seat
	}
	if perspective < 0 || perspective >= len(m.Seats) {
		perspective = 0
	}
	v := Snapshot{
		GameNumber:        max(1, m.GameNumber),
		RematchVotes:      append([]int{}, m.RematchVotes...),
		Paused:            r.recovering,
		ReconnectDeadline: r.deadline,
		Updating:          updating,
		CPUController:     r.controllerSeat(m),
		CPUPaused:         len(m.Options.CPUSeats) > 0 && m.State != nil && m.State.Phase != rules.MatchOver && r.controller == "",
		Options:           m.Options,
		Code:              code,
		Private:           m.Private,
		Config:            m.Config,
		Seats:             append([]Seat{}, m.Seats...),
		Seat:              seat,
		Perspective:       perspective,
		Deadline:          m.Deadline,
		ServerTime:        time.Now(),
		Signals:           []Signal{},
		Sequence:          m.Sequence,
	}
	v.Options.CPUSeats = append([]int(nil), m.Options.CPUSeats...)
	if m.State != nil {
		view := rules.ViewFor(*m.State, perspective, seat < 0)
		if v.Updating {
			view.Legal = []rules.Command{}
		}
		v.State = &view
	}
	for _, signal := range m.Signals {
		if signal.Visible[perspective] {
			v.Signals = append(v.Signals, signal)
		}
	}
	return v
}

type Listing struct {
	CPUPlayers   int    `json:"cpuPlayers"`
	Code         string `json:"code"`
	Players      int    `json:"players"`
	Capacity     int    `json:"capacity"`
	Target       int    `json:"target"`
	FlorRequired bool   `json:"florRequired"`
	Started      bool   `json:"started"`
	Host         string `json:"host"`
}

func (h *Host) List() []Listing {
	h.mu.RLock()
	defer h.mu.RUnlock()
	list := make([]Listing, 0, len(h.listings))
	for _, listing := range h.listings {
		list = append(list, listing)
	}
	return list
}

type Input struct {
	CPUSeat      *int          `json:"cpuSeat,omitempty"`
	CPUKind      string        `json:"cpuKind,omitempty"`
	CPUToken     string        `json:"cpuToken,omitempty"`
	ID           string        `json:"id"`
	Revision     uint64        `json:"revision"`
	Command      rules.Command `json:"command"`
	Chat         string        `json:"chat,omitempty"`
	Signal       string        `json:"signal,omitempty"`
	MemoryHand   *int          `json:"memoryHand,omitempty"`
	MemoryCursor *int          `json:"memoryCursor,omitempty"`
}

func (h *Host) Handle(ctx context.Context, code string, user store.User, input Input) error {
	return h.HandleFromConnection(ctx, code, user, input, "")
}

// HandleFromConnection binds delegated CPU actions to the server-issued socket
// identity. A browser cannot claim authority by sending another user's ID.
func (h *Host) HandleFromConnection(ctx context.Context, code string, user store.User, input Input, connectionID string) error {
	if input.ID == "" || len(input.ID) > 80 {
		return fmt.Errorf("identificador de acción inválido")
	}
	r := h.lockRoom(code)
	if r == nil {
		return fmt.Errorf("no encontramos esa mesa")
	}
	defer r.mu.Unlock()
	m := r.match
	seat := seatOf(m, user.ID)
	if h.Updating() && input.CPUSeat != nil {
		return fmt.Errorf("la partida está en pausa")
	}
	if h.Updating() && input.Chat == "" && input.Signal == "" && input.Command.Type != "leave" {
		return fmt.Errorf("la partida está en pausa mientras actualizamos el juego")
	}
	if input.CPUSeat != nil {
		cpuSeat := *input.CPUSeat
		connection := r.connections[connectionID]
		if connectionID == "" || r.controller != connectionID || connection.userID != user.ID ||
			cpuSeat < 0 || cpuSeat >= len(m.Seats) || !m.Seats[cpuSeat].CPU ||
			input.Chat != "" || (input.Signal != "" && connection.cpuVersion != 2) || input.Command.Type == "leave" || input.Command.Type == "rematch" {
			return fmt.Errorf("no tienes el control de ese jugador CPU")
		}
		seat = cpuSeat
	}
	if input.CPUKind == "memory" {
		return r.advanceCPUMemory(user.ID, connectionID, input)
	}
	if len(m.Options.CPUSeats) > 0 && r.controller == "" && input.Chat == "" && input.Signal == "" && input.Command.Type != "leave" && input.Command.Type != "rematch" {
		return fmt.Errorf("esperando a un jugador para continuar con la CPU")
	}
	key := user.ID + ":" + input.ID
	if _, exists := m.Recent[key]; exists {
		return nil
	}
	if input.Chat == "" && input.Signal == "" && input.Command.Type == "rematch" {
		return h.rematch(ctx, r, user, input, key)
	}
	if !h.Updating() && input.Chat == "" && (input.Signal == "" || input.CPUSeat != nil) && m.State != nil && !m.Deadline.IsZero() && !time.Now().Before(m.Deadline) {
		if err := h.expire(ctx, r, m); err != nil {
			return err
		}
		m = r.match
	}
	v2 := input.CPUSeat != nil && r.connections[connectionID].cpuVersion == 2
	var memoryAck *cpuMemoryCursor
	if v2 {
		work := r.cpuWorkV2(m)
		if work.View == nil || work.Seat != seat || input.CPUToken == "" || input.CPUToken != work.Token || input.CPUKind != work.Kind {
			return fmt.Errorf("la decisión CPU quedó desactualizada")
		}
		if input.MemoryHand != nil || input.MemoryCursor != nil {
			if input.MemoryHand == nil || input.MemoryCursor == nil || work.Memory == nil ||
				!work.Memory.Complete || work.Memory.End != work.Memory.Total ||
				*input.MemoryHand != work.Memory.Hand || *input.MemoryCursor != work.Memory.End {
				return fmt.Errorf("la memoria CPU quedó desactualizada")
			}
			memoryAck = &cpuMemoryCursor{Game: m.GameNumber, Hand: *input.MemoryHand, Cursor: *input.MemoryCursor}
		}
		if work.Kind == "signal" {
			if input.Command != (rules.Command{}) || (input.Signal != "none" && !validSignal(input.Signal)) {
				return fmt.Errorf("seña CPU inválida")
			}
			if !learning.TruthfulSignal(*work.View, input.Signal) {
				return fmt.Errorf("la CPU solo puede enviar señas verdaderas")
			}
		} else if input.Signal != "" {
			return fmt.Errorf("seña CPU fuera de oportunidad")
		}
	} else if input.CPUKind != "" || input.CPUToken != "" || input.MemoryHand != nil || input.MemoryCursor != nil {
		return fmt.Errorf("protocolo CPU no negociado")
	}
	next := clone(m)
	if v2 && input.CPUKind == "signal" {
		next.CPUCommunication.StartHand(m.State.HandNumber)
		if !next.CPUCommunication.Consume(seat, m.State.Round, 0, m.Config.Players, [4]bool{}) {
			return fmt.Errorf("oportunidad CPU consumida")
		}
	}
	switch {
	case v2 && input.CPUKind == "signal" && input.Signal == "none":
		// Consumed privately: no signal event and no deadline renewal.
		next.captureCPUMemory(seat)
	case input.Chat != "":
		message := strings.TrimSpace(input.Chat)
		if message == "" || len([]rune(message)) > 500 {
			return fmt.Errorf("el mensaje debe tener entre 1 y 500 caracteres")
		}
		next.appendChat(Chat{ID: m.Sequence + 1, Name: user.Name, Text: message, Spectator: seat < 0})
	case input.Signal != "":
		if seat < 0 || m.State == nil || m.State.Phase != rules.Playing {
			return fmt.Errorf("no puedes hacer señas ahora")
		}
		if m.Config.Players != 4 {
			return fmt.Errorf("las señas son solo para partidas 2v2")
		}
		if !validSignal(input.Signal) {
			return fmt.Errorf("seña inválida")
		}
		signal := Signal{ID: m.Sequence + 1, Seat: seat, Kind: input.Signal}
		for other := range m.Seats {
			if other%2 == seat%2 {
				signal.Visible[other] = true
			} else {
				roll, err := randomInt(10)
				if err != nil {
					return err
				}
				signal.Visible[other] = roll == 0
			}
		}
		next.CPUCommunication.StartHand(m.State.HandNumber)
		next.CPUCommunication.Record(learning.Signal{Seat: signal.Seat, Kind: signal.Kind}, signal.Visible)
		next.recordCPUSignal(signal)
		next.Signals = append(next.Signals, signal)
		next.StoredSignals = append(next.StoredSignals, persistedSignal{Value: signal, Visibility: signal.Visible})
		if len(next.StoredSignals) > 20 {
			next.StoredSignals = next.StoredSignals[len(next.StoredSignals)-20:]
		}
		if len(next.Signals) > 20 {
			next.Signals = next.Signals[len(next.Signals)-20:]
		}
	default:
		if seat < 0 {
			return fmt.Errorf("los espectadores no pueden jugar cartas")
		}
		if m.State == nil {
			if input.Command.Type != "leave" {
				return fmt.Errorf("esperando a los demás jugadores")
			}
			next.Seats[seat] = Seat{}
			if !r.hasConnectedPlayer(next) {
				return h.closeVacantRoom(ctx, r, next)
			}
		} else {
			if input.Revision != m.State.Revision {
				return fmt.Errorf("la mesa cambió. Revisa el estado actualizado")
			}
			if input.CPUSeat != nil && cpuDefersCanto(m, seat) {
				return fmt.Errorf("el canto debe responderlo un jugador humano del equipo")
			}
			state, events, err := rules.Apply(*m.State, seat, input.Command)
			if err != nil {
				return fmt.Errorf("esa jugada no está disponible ahora")
			}
			next.State = &state
			next.recordEvents(events)
			next.Deadline = time.Now().Add(30 * time.Second)
			if state.Phase == rules.HandOver {
				next.Deadline = time.Now().Add(5 * time.Second)
			}
			if state.Phase == rules.MatchOver {
				next.Deadline = time.Time{}
			}
		}
	}
	next.Sequence++
	next.Recent[key] = next.Sequence
	for id, sequence := range next.Recent {
		if sequence+256 < next.Sequence {
			delete(next.Recent, id)
		}
	}
	if err := h.commit(ctx, r, next); err != nil {
		return err
	}
	if memoryAck != nil {
		connection := r.connections[connectionID]
		connection.memoryCursors[seat] = *memoryAck
		r.connections[connectionID] = connection
	}
	return nil
}

func validSignal(signal string) bool {
	return signal == "perico" || signal == "perica" || signal == "seven_spades" || signal == "seven_coins" || signal == "receta"
}

func (m *Match) recordEvents(events []rules.Event) {
	// One command can announce both teams' privo values. Give every event a
	// distinct stable ID, including across hands that clear the recent log.
	nextID := m.Sequence + 1
	for _, previous := range [][]GameEvent{m.Events, m.CantoHistory} {
		if len(previous) > 0 {
			nextID = max(nextID, previous[len(previous)-1].ID+1)
		}
	}
	added := make([]GameEvent, 0, len(events))
	var cantos []GameEvent
	for _, event := range events {
		record := GameEvent{
			ID:    nextID,
			Hand:  m.State.HandNumber,
			Event: event,
		}
		nextID++
		added = append(added, record)
		if isCanto(event) {
			cantos = append(cantos, record)
		}
	}
	m.Events = appendRetained(m.Events, added, 24)
	if len(cantos) > 0 {
		m.CantoHistory = appendRetained(m.CantoHistory, cantos, 0)
		m.cantoRevision = &historyRevision{}
	}
}

func isCanto(event rules.Event) bool {
	return event.Type == "call" || event.Type == "respond" || event.Type == "privo" || event.Text != ""
}

func (h *Host) Subscribe(code string) (<-chan struct{}, func()) {
	channel := make(chan struct{}, 1)
	r := h.lockRoom(code)
	if r == nil {
		channel <- struct{}{}
		return channel, func() {}
	}
	r.listeners[channel] = true
	r.mu.Unlock()
	return channel, func() {
		r.mu.Lock()
		defer r.mu.Unlock()
		delete(r.listeners, channel)
	}
}

func (h *Host) Run(ctx context.Context) {
	ticker := time.NewTicker(250 * time.Millisecond)
	defer ticker.Stop()
	var workers sync.WaitGroup
	defer workers.Wait()
	for {
		select {
		case <-ctx.Done():
			return
		case now := <-ticker.C:
			if err := h.publishListings(); err != nil {
				h.log.Error("publish listings", "error", err)
			}
			if h.Updating() {
				continue
			}
			h.mu.RLock()
			rooms := make([]*room, 0, len(h.rooms))
			for _, r := range h.rooms {
				rooms = append(rooms, r)
			}
			h.mu.RUnlock()
			for _, r := range rooms {
				// Busy rooms are retried next tick. Due rooms retain their
				// lock in the worker, bounding timer work to one per room.
				if !r.mu.TryLock() {
					continue
				}
				m := r.match
				vacant := m != nil && !r.deadline.IsZero() && !now.Before(r.deadline)
				timedOut := m != nil && m.State != nil && !m.Deadline.IsZero() && !now.Before(m.Deadline) &&
					(len(m.Options.CPUSeats) == 0 || r.controller != "")
				if !vacant && !timedOut {
					r.mu.Unlock()
					continue
				}
				workers.Go(func() {
					defer r.mu.Unlock()
					if ctx.Err() != nil || h.Updating() {
						return
					}
					if vacant {
						if err := h.closeVacantRoom(ctx, r, m); err != nil {
							h.log.Error("close vacant room", "code", m.Code, "error", err)
						}
					} else if err := h.expire(ctx, r, m); err != nil && !errors.Is(err, context.Canceled) {
						h.log.Error("match timeout failed", "code", m.Code, "error", err)
					}
				})
			}
		}
	}
}

func (h *Host) expire(ctx context.Context, r *room, m *Match) error {
	next := clone(m)
	var state rules.State
	var events []rules.Event
	var err error
	if m.State.Phase == rules.HandOver {
		deck, drawErr := shuffledDeck()
		if drawErr != nil {
			return drawErr
		}
		state, err = rules.StartHand(*m.State, deck)
		next.Signals = nil
		next.StoredSignals = nil
		next.CPUCommunication.StartHand(state.HandNumber)
		next.Events = nil
	} else {
		choice := 0
		if m.State.Phase == rules.Cutting {
			choice, err = randomInt(39)
			choice++
		} else if m.State.Pending == nil {
			choice, err = randomInt(len(m.State.Remaining(m.State.Turn)))
		}
		if err != nil {
			return err
		}
		state, events, err = rules.Timeout(*m.State, choice)
	}
	if err != nil {
		return err
	}
	next.State = &state
	next.recordEvents(events)
	next.Sequence++
	next.Deadline = time.Now().Add(30 * time.Second)
	if state.Phase == rules.HandOver {
		next.Deadline = time.Now().Add(5 * time.Second)
	}
	if state.Phase == rules.MatchOver {
		next.Deadline = time.Time{}
	}
	return h.commit(ctx, r, next)
}
