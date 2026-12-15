# Speaking script: Steam Bundle Recommender

About 7 minutes of talking, then the demo, then questions. Speak at a relaxed pace, about 130 words a minute.

- **▶** means press the down arrow, Space or the clicker once. There are 20 presses in total.
- Don't read the screen word for word. The screen shows the number; you say what it means.
- The split between speakers follows who built each part. Swap lines freely.

| Speaker | Scenes | About |
|---|---|---|
| Ken | Start, backlog, pipeline | 1 min 30 s |
| Yashas | Sprites, co-op, high scores, lights on | 3 min 15 s |
| Ken | Loot | 45 s |
| Lucas | Wanna try (demo), season 2026, end | 1 min 30 s, plus the demo |

---

## Ken

### Start: Washington Square
*(Page open on the title. Full screen with F11.)*

Hi everyone. Steam has tens of thousands of games, and most players only ever see the famous ones. We built a recommender that answers two questions. Which game will you love next? And which hidden games belong in a bundle with it?

Our little student here is going to take the R train from Washington Square to Tandon. Every stop is one part of our project.

**▶**

### The backlog

We used a public Steam dataset: about 88,000 players from Australia and 5 million games they own.

Watch the cartridges. 36 out of every 100 games people own have never been played, not even once. So owning a game doesn't mean you like it.

**▶**

That's why we don't score what people bought. We score what they played. A positive review counts the most. Lots of playtime counts a lot. A game you never opened counts for nothing.

**▶**

### The pipeline: 8 St-NYU

Here's our whole pipeline as a subway line, all built in Spark. Each stop is one step, with one number. We read 5 million owned games, cleaned them down to about 12,000 games we can recommend, and hid one game for 59,000 players to test on later. Then come the models Yashas will explain, the top-20 lists for every player, 180,000 bundles, and 17,000 played-together patterns that explain them.

Now Yashas will show you what the model learns.

**▶**

---

## Yashas

### Taste sprites: Prince St

Our main model is called ALS. For each game, it learns 64 numbers. This is Portal 2. The model never sees the title, the trailer or the genre. It only sees who played what.

**▶**

64 numbers fit in an 8 by 8 grid, so we drew them as a sprite. Orange is a high number and teal is a negative one. Every game gets a sprite, and so does every player.

**▶**

Now look at the pairs. Portal and Portal 2. Two truck simulators. Two years of Football Manager. Nobody told the model they're related. It worked that out just from who plays them. When your sprite looks like a game's sprite, that's a good recommendation.

**▶**

### Co-op mode: Canal St

But a brand-new player has almost no sprite. With one game we're mostly guessing.

**▶**

So new players start in co-op. Our final model is called Blend. At first it leans on popular games, and the more you play, the more it trusts your own taste. On the chart: with just one known game, taste alone finds the right game about 10% of the time. Blend finds it 25% of the time.

**▶**

### High scores: City Hall

How do we know any of this works? We took 59,356 players and hid one game each player had played. Then the model got 20 guesses. A hit means the hidden game was in those 20.

The simplest idea is to recommend whatever is most popular. That finds the game for 27 players out of 100. That's the score to beat.

**▶**

Learning each player's taste finds it for 38 out of 100. That's 40% better than popular games.

**▶**

Blend scores 37. We gave up one point on purpose, and the next stop shows why. One more thing: we ran this test only once, at the very end, after every decision was locked. So nothing was tuned to make it look good.

**▶**

### Lights on: under the East River

Each square here is one of the 11,790 games we can recommend. If you only recommend popular games, you light up 195 of them. The rest of the store stays dark.

**▶**

Learning taste lights up about 1,700 games, because different players get different lists.

**▶**

And our torch: we give lesser-known games a small boost, then blend. That lights up 2,694 games, 14 times as many as popular picks. That's the point we gave up for.

Ken, the bundles.

**▶**

---

## Ken

### The loot: Court St

**▶**

This is a real bundle for one real, anonymous player in our data. Every bundle has one game you'll recognize, here Scribblenauts. The rest are hidden gems that match your taste.

**▶**

The price fits the player's own budget, which we estimate from the games they already bought. That's true for 94% of our bundles. For 46%, we can also say which games people often play together. We found those patterns with FP-Growth.

Lucas, show them it works on real people.

**▶**

---

## Lucas

### Wanna try?: Jay St-MetroTech

This part is live. Anyone with a public Steam profile can paste their link here. We read the library, draw your taste sprite, and open your loot.

*(Paste a volunteer's profile link, or your own, and press Open my loot. Read the sprite and one bundle aloud. Switch between Best match, Explore and Budget.)*

*(If the internet or Steam fails: click "No volunteers? Use our test player" and say "This is a made-up library, so you can see how it works.")*

**▶**

### Season 2026: back on the street

What you just used isn't the 2016 model. The 2016 data is our graded experiment, but people today play newer games. So we trained a second model on current Steam libraries. It knows 5,793 games released since 2016.

We tested it on 702 accounts it had never seen. Every version of it beat recommending popular games, and for newer games the best one found almost twice as many.

**▶**

### NYU Tandon

And we made it to Tandon.

To be honest about the limits: we showed we can find games people will play. We haven't shown they would buy the bundle. That needs real players and real prices. Games that almost nobody owns are still hard. Next, we'd teach the model to read tags and descriptions.

Now let me show you the full app.

*(Click "Open the full app" for the 5-minute demo.)*

---

## If they ask (short answers)

| Question | Answer |
|---|---|
| Is this AI? | It's a recommender. It ranks real games. Nothing is generated. |
| Why not just use popularity? | It's 11 points worse, and it only ever shows about 200 games. |
| How do you know you didn't cheat on the test? | We picked everything using separate games. The final test ran once, at the end. |
| Is 37 vs 38% a real difference? | Yes, it's small but real. We chose Blend because it helps new players and shows far more games. |
| Why Spark if it runs on one laptop? | It's 5 million player-game pairs. Spark handles that comfortably, and the same code scales to a cluster. |
| What is FP-Growth? | It finds games that the same people tend to play together, like "people who play Half-Life 2 often play Portal". |
| What about a brand-new player? | Blend starts from popular games and switches to their taste as they play. |
| Can you compare 2016 and 2026 numbers? | No. Different players, games and tests. We only compare models within the same year. |
| Is the bundle price real? | The 25% discount is a simulation, based on 126 real Steam bundles. |
| Do you store our Steam data? | No. The library is read once to make the picks and isn't saved. |
