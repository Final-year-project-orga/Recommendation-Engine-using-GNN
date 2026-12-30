import React, { useState, useEffect } from 'react';
import axios from 'axios';
import {
  Gamepad2, Search, ShoppingCart, Heart, User, Sparkles,
  Star, ShieldCheck, Check, Play, Info, Filter, Server, RefreshCw, X, Plus, Database, Compass
} from 'lucide-react';
import './App.css';

const API_BASE = "http://localhost:8000/api";

function App() {
  const [userId, setUserId] = useState("U0");
  const [activeTab, setActiveTab] = useState("recommendations"); // "recommendations" or "catalog"
  const [topK, setTopK] = useState(5);
  const [selectedGenre, setSelectedGenre] = useState("");
  const [selectedPlatform, setSelectedPlatform] = useState("");
  const [searchQuery, setSearchQuery] = useState("");

  const [recommendations, setRecommendations] = useState([]);
  const [catalogGames, setCatalogGames] = useState([]);
  const [modelInfo, setModelInfo] = useState(null);
  const [filtersMeta, setFiltersMeta] = useState({ genres: [], platforms: [] });
  const [healthStatus, setHealthStatus] = useState(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const [cart, setCart] = useState([]);
  const [wishlist, setWishlist] = useState([]);
  const [activeGame, setActiveGame] = useState(null);
  const [showCartModal, setShowCartModal] = useState(false);

  // Fetch metadata and health on mount
  useEffect(() => {
    fetchMetadata();
    fetchCatalog();
  }, []);

  // Fetch recommendations when user or filters change
  useEffect(() => {
    if (activeTab === "recommendations") {
      fetchRecommendations();
    }
  }, [userId, topK, selectedGenre, selectedPlatform, activeTab]);

  const fetchMetadata = async () => {
    try {
      const healthRes = await axios.get(`${API_BASE}/health`);
      setHealthStatus(healthRes.data);

      const infoRes = await axios.get(`${API_BASE}/model/info`);
      setModelInfo(infoRes.data);

      const filtersRes = await axios.get(`${API_BASE}/filters`);
      setFiltersMeta(filtersRes.data);
    } catch (err) {
      console.error("Failed to connect to backend:", err);
      setError("Backend API is offline or unreachable. Make sure uvicorn is running on port 8000.");
    }
  };

  const fetchRecommendations = async () => {
    setLoading(true);
    setError(null);
    try {
      let url = `${API_BASE}/recommendations/${userId}?top_k=${topK}`;
      if (selectedGenre) url += `&genre=${encodeURIComponent(selectedGenre)}`;
      if (selectedPlatform) url += `&platform=${encodeURIComponent(selectedPlatform)}`;

      const res = await axios.get(url);
      setRecommendations(res.data.recommendations || []);
    } catch (err) {
      console.error("Error fetching recommendations:", err);
      setError(err.response?.data?.detail || "Failed to fetch recommendations from GNN engine.");
      setRecommendations([]);
    } finally {
      setLoading(false);
    }
  };

  const fetchCatalog = async () => {
    try {
      const res = await axios.get(`${API_BASE}/recommendations/${userId}?top_k=50`);
      setCatalogGames(res.data.recommendations || []);
    } catch (err) {
      console.error("Error fetching catalog:", err);
    }
  };

  const recordInteraction = async (gameId, behavior) => {
    try {
      await axios.post(`${API_BASE}/interactions`, {
        user_id: userId,
        game_id: String(gameId),
        behavior: behavior
      });
      // Refetch recommendations immediately so preferences adapt dynamically
      fetchRecommendations();
    } catch (err) {
      console.error("Failed to record interaction:", err);
    }
  };

  const toggleWishlist = (game) => {
    const isWishlisted = wishlist.some(item => item.game_id === game.game_id);
    if (isWishlisted) {
      setWishlist(wishlist.filter(item => item.game_id !== game.game_id));
    } else {
      setWishlist([...wishlist, game]);
      recordInteraction(game.game_id, "wishlist");
    }
  };

  const addToCart = (game) => {
    if (!cart.some(item => item.game_id === game.game_id)) {
      setCart([...cart, game]);
      recordInteraction(game.game_id, "buy");
    }
    setShowCartModal(true);
  };

  // Filter games based on search query
  const displayedGames = (activeTab === "recommendations" ? recommendations : catalogGames).filter(game =>
    game.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
    game.genres?.some(g => g.toLowerCase().includes(searchQuery.toLowerCase()))
  );

  const topGame = activeTab === "recommendations" ? displayedGames[0] : null;
  const gridGames = activeTab === "recommendations" ? displayedGames.slice(1) : displayedGames;

  return (
    <div className="steam-container">
      {/* Top Steam Global Bar */}
      <header className="steam-global-nav">
        <div className="nav-content">
          <div className="logo-area">
            <Gamepad2 className="logo-icon" size={28} />
            <span className="logo-text">STEAM <span className="gnn-badge">GNN + MONGODB ATLAS</span></span>
          </div>
          <nav className="global-links">
            <a
              href="#store"
              className={activeTab === "recommendations" ? "active" : ""}
              onClick={() => setActiveTab("recommendations")}
            >
              RECOMMENDED FOR YOU
            </a>
            <a
              href="#catalog"
              className={activeTab === "catalog" ? "active" : ""}
              onClick={() => setActiveTab("catalog")}
            >
              BROWSE ALL GAMES (MONGODB)
            </a>
          </nav>
          <div className="user-profile-widget">
            <User size={16} />
            <select
              value={userId}
              onChange={(e) => setUserId(e.target.value)}
              className="user-select"
            >
              <option value="U0">Shopper U0 (Saptarshi)</option>
              <option value="U1">Shopper U1 (Swarnava)</option>
              <option value="U2">Shopper U2 (Shubhadip)</option>
              <option value="U3">Shopper U3 (Retovash)</option>
              <option value="U4">Shopper U4 (Guest)</option>
            </select>
          </div>
        </div>
      </header>

      {/* Steam Sub Navigation */}
      <div className="steam-sub-nav">
        <div className="sub-nav-content">
          <div className="store-tabs">
            <span
              className={`tab ${activeTab === 'recommendations' ? 'active' : ''}`}
              onClick={() => setActiveTab('recommendations')}
            >
              <Sparkles size={14} /> Top {topK} GNN Picks (Adapts Live)
            </span>
            <span
              className={`tab ${activeTab === 'catalog' ? 'active' : ''}`}
              onClick={() => setActiveTab('catalog')}
            >
              <Database size={14} /> Full Game Catalog (Search & Explore)
            </span>
          </div>
          <div className="nav-right-actions">
            {/* Search Bar */}
            <div className="search-bar-container">
              <Search size={14} className="search-icon" />
              <input
                type="text"
                placeholder={activeTab === "recommendations" ? "Search recommendations..." : "Search all games in MongoDB..."}
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="search-input"
              />
              {searchQuery && (
                <button className="search-clear" onClick={() => setSearchQuery("")}><X size={12} /></button>
              )}
            </div>
            <button className="icon-btn" onClick={() => setShowCartModal(true)} title="Cart">
              <ShoppingCart size={18} />
              <span className="badge">{cart.length}</span>
            </button>
            <button className="icon-btn" title="Wishlist">
              <Heart size={18} />
              <span className="badge">{wishlist.length}</span>
            </button>
            <span className={`status-pill ${healthStatus?.status === 'healthy' ? 'online' : 'offline'}`}>
              <Server size={14} /> {healthStatus?.status === 'healthy' ? 'Qdrant Cloud + MongoDB Atlas' : 'Connecting...'}
            </span>
          </div>
        </div>
      </div>

      {/* Main Content Area */}
      <main className="steam-main">
        {/* Hero Spotlight (#1 Game) - Only on Recommendations Tab when no search query */}
        {activeTab === "recommendations" && topGame && !searchQuery && (
          <section className="hero-spotlight">
            <div
              className="spotlight-banner"
              style={{
                backgroundImage: `linear-gradient(90deg, rgba(23,26,33,0.95) 0%, rgba(27,40,56,0.85) 50%, rgba(42,71,94,0.6) 100%), url(${topGame.image_url || 'https://images.unsplash.com/photo-1538481199705-c710c4e965fc?auto=format&fit=crop&w=1200&q=80'})`,
                backgroundSize: 'cover',
                backgroundPosition: 'center'
              }}
            >
              <div className="spotlight-info">
                <div className="spotlight-tag">
                  <Sparkles size={14} /> #1 Most Recommended for {userId} (Adapts to Wishlist / Purchases)
                </div>
                <h1>{topGame.name}</h1>
                <p className="spotlight-desc">
                  When you wishlist or buy games, your preference vector adapts in real-time, instantly reshuffling your recommendations!
                </p>
                <div className="spotlight-meta">
                  <span className="genre-tag">{topGame.genres?.[0] || 'Action'}</span>
                  <span className="rating-tag"><Star size={14} fill="#66c0f4" /> {topGame.rating} / 5.0</span>
                  <span className="score-tag">Match: {(topGame.score * 100).toFixed(1)}%</span>
                </div>
                <div className="spotlight-actions">
                  <span className="price">${topGame.price != null ? topGame.price.toFixed(2) : "24.99"}</span>
                  <button className="btn-primary" onClick={() => addToCart(topGame)}>
                    Add to Cart & Adapt
                  </button>
                  <button className="btn-secondary" onClick={() => toggleWishlist(topGame)} title="Wishlist">
                    <Heart size={16} fill={wishlist.some(w => w.game_id === topGame.game_id) ? "#66c0f4" : "none"} />
                  </button>
                  <button className="btn-secondary" onClick={() => setActiveGame(topGame)}>
                    <Info size={16} /> Details
                  </button>
                </div>
              </div>
            </div>
          </section>
        )}

        {/* Filter & Toolbar */}
        <section className="store-toolbar">
          <div className="toolbar-left">
            <h2>
              {activeTab === "recommendations" ? `Top ${topK} Recommendations for ${userId}` : "Browse MongoDB Atlas Game Catalog"}
            </h2>
            <p>
              {activeTab === "recommendations" ? "Personalized via LightGCN & Qdrant Cloud (Real-time Session Learning)" : "Explore all available games, search by title or genre"}
            </p>
          </div>
          <div className="toolbar-right">
            <div className="filter-group">
              <Filter size={14} />
              <select value={selectedGenre} onChange={(e) => setSelectedGenre(e.target.value)}>
                <option value="">All Genres</option>
                {filtersMeta.genres.map(g => <option key={g} value={g}>{g}</option>)}
              </select>
              <select value={selectedPlatform} onChange={(e) => setSelectedPlatform(e.target.value)}>
                <option value="">All Platforms</option>
                {filtersMeta.platforms.map(p => <option key={p} value={p}>{p}</option>)}
              </select>
              {activeTab === "recommendations" && (
                <select value={topK} onChange={(e) => setTopK(Number(e.target.value))}>
                  <option value={5}>Top 5</option>
                  <option value={10}>Top 10</option>
                  <option value={20}>Top 20</option>
                </select>
              )}
              <button className="btn-refresh" onClick={fetchRecommendations} title="Refresh Recommendations">
                <RefreshCw size={14} className={loading ? "spinning" : ""} />
              </button>
            </div>
          </div>
        </section>

        {/* Loading / Error / Empty States */}
        {error && (
          <div className="error-banner">
            <Info size={18} /> {error}
          </div>
        )}

        {loading && (
          <div className="loading-state">
            <RefreshCw className="spinning" size={32} />
            <p>Querying Qdrant Cloud vector index and updating user preference space...</p>
          </div>
        )}

        {!loading && displayedGames.length === 0 && (
          <div className="empty-state">
            <Gamepad2 size={48} />
            <p>No games found matching your search "{searchQuery}" or filters.</p>
          </div>
        )}

        {/* Game Grid */}
        {!loading && (activeTab === "recommendations" ? gridGames : displayedGames).length > 0 && (
          <div className="game-grid">
            {(activeTab === "recommendations" && !searchQuery ? gridGames : displayedGames).map((game, idx) => (
              <div key={game.game_id} className="steam-game-card" onClick={() => setActiveGame(game)}>
                <div
                  className="card-thumbnail"
                  style={{
                    backgroundImage: `url(${game.image_url || 'https://images.unsplash.com/photo-1538481199705-c710c4e965fc?auto=format&fit=crop&w=400&q=80'})`,
                    backgroundSize: 'cover',
                    backgroundPosition: 'center'
                  }}
                >
                  {activeTab === "recommendations" && <span className="rank-badge">#{idx + 2}</span>}
                </div>
                <div className="card-content">
                  <h3>{game.name}</h3>
                  <div className="card-genres">
                    {game.genres?.map(g => <span key={g} className="badge-genre">{g}</span>)}
                  </div>
                  <div className="card-footer">
                    <div className="price-tag">${game.price != null ? game.price.toFixed(2) : "19.99"}</div>
                    <div className="card-buttons" onClick={(e) => e.stopPropagation()}>
                      <button className="btn-cart-sm" onClick={() => addToCart(game)} title="Add to Cart">
                        <Plus size={14} /> Buy
                      </button>
                      <button className="btn-wish-sm" onClick={() => toggleWishlist(game)} title="Wishlist">
                        <Heart size={14} fill={wishlist.some(w => w.game_id === game.game_id) ? "#66c0f4" : "none"} />
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </main>

      {/* Game Details Modal */}
      {activeGame && (
        <div className="modal-backdrop" onClick={() => setActiveGame(null)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <button className="modal-close" onClick={() => setActiveGame(null)}><X size={20} /></button>
            <div className="modal-header">
              <img src={activeGame.image_url} alt={activeGame.name} className="modal-thumb" />
              <div>
                <h2>{activeGame.name}</h2>
                <p className="modal-dev">Developer: MongoDB Atlas / Qdrant Cloud</p>
              </div>
            </div>
            <div className="modal-body">
              <div className="modal-section">
                <h4>Genres & Platforms</h4>
                <div className="genres-list">
                  {activeGame.genres?.map(g => <span key={g} className="badge-genre">{g}</span>)}
                </div>
                <p style={{ marginTop: '8px' }}><strong>Platforms:</strong> {activeGame.platforms?.join(", ") || "PC"}</p>
              </div>
              <div className="modal-section">
                <h4>Recommendation Insights</h4>
                <p><strong>Game ID:</strong> {activeGame.game_id}</p>
                {activeGame.score && <p><strong>Recommendation Score:</strong> {(activeGame.score * 100).toFixed(2)}%</p>}
                {activeGame.gnn_similarity && <p><strong>Vector Similarity:</strong> {activeGame.gnn_similarity?.toFixed(4)}</p>}
                <p><strong>Rating:</strong> ⭐ {activeGame.rating} / 5.0</p>
              </div>
            </div>
            <div className="modal-footer">
              <span className="modal-price">${activeGame.price != null ? activeGame.price.toFixed(2) : "29.99"}</span>
              <button className="btn-primary" onClick={() => { addToCart(activeGame); setActiveGame(null); }}>
                Add to Cart & Adapt
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Cart Modal */}
      {showCartModal && (
        <div className="modal-backdrop" onClick={() => setShowCartModal(false)}>
          <div className="modal-content cart-modal" onClick={(e) => e.stopPropagation()}>
            <button className="modal-close" onClick={() => setShowCartModal(false)}><X size={20} /></button>
            <h2>Your Steam Shopping Cart ({cart.length})</h2>
            {cart.length === 0 ? (
              <p className="empty-cart">Your cart is empty. Add games from recommendations or catalog!</p>
            ) : (
              <div className="cart-items">
                {cart.map((item, idx) => (
                  <div key={idx} className="cart-item">
                    <span>{item.name}</span>
                    <span>${item.price != null ? item.price.toFixed(2) : "19.99"}</span>
                  </div>
                ))}
                <div className="cart-total">
                  <span>Total:</span>
                  <span>${cart.reduce((acc, item) => acc + (Number(item.price) || 19.99), 0).toFixed(2)}</span>
                </div>
                <button className="btn-primary checkout-btn" onClick={() => { alert("Purchase successful! Recommendations have adapted to your purchase."); setCart([]); setShowCartModal(false); }}>
                  Complete Purchase (Demo)
                </button>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Steam Footer */}
      <footer className="steam-footer">
        <p>© 2026 Valve Corporation & GNN Recommendation Research Team. All rights reserved.</p>
        <p>Game Metadata fetched from MongoDB Atlas • Real-time Session Adaptation powered by Qdrant Cloud.</p>
      </footer>
    </div>
  );
}

export default App;
