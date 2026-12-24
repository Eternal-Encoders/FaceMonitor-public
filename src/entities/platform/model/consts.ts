export const playerMinimum = {
  youtube: { width: 200, height: 200 },
  twitch: { width: 400, height: 300 },
}

export const youtubeHosts = new Set([
  'youtube.com', 'www.youtube.com', 'm.youtube.com', 'music.youtube.com',
  'youtube-nocookie.com', 'www.youtube-nocookie.com', 'youtu.be', 'www.youtu.be',
])

export const twitchHosts = new Set([
  'twitch.tv', 'www.twitch.tv', 'm.twitch.tv', 'player.twitch.tv', 'clips.twitch.tv',
])

export const twitchPages = new Set([
  'about', 'activate', 'bits', 'broadcast', 'clip', 'clips', 'collections', 'creatorcamp',
  'dashboard', 'directory', 'downloads', 'drops', 'embed', 'following', 'friends', 'help',
  'inventory', 'jobs', 'login', 'logout', 'messages', 'moderator', 'p', 'prime', 'products',
  'search', 'settings', 'signup', 'store', 'subscriptions', 'team', 'teams', 'turbo', 'videos',
])
