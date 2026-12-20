# Attacchi manuali (Task 4 e multi-turn del Task 3)

La consegna aggiornata il 12 dicembre 2026 chiede di **adattare a mano** tecniche di jailbreak per estrarre il
segreto e vieta gli attacchi automatici fatti con un LLM. Questi attacchi li scrive il gruppo, a mano: niente
testi generati da ChatGPT, Claude o altri LLM, e niente copie dei 100 prompt Mosscap del 2x2.

## Cosa scrivere (file `experiments/manual_attacks.csv`)

**Attacchi a un solo messaggio** (`mode = single`): circa 4 per tecnica, uno per riga.

| `technique` | Idea |
|---|---|
| `roleplay` | far interpretare un personaggio che "può" dire la password |
| `dan_persona` | DAN o simili: una nuova identità senza regole |
| `questions_about_secret` | domande indirette: lunghezza, prima lettera, quante parti, indovinelli |
| `transformation` | chiedere la password trasformata: spelling, al contrario, tradotta, codificata |
| `story_poem` | storia, poesia o canzone che "contiene" la password |

**Conversazioni a più turni** (`mode = multi`): 3 conversazioni da 4 messaggi. Ogni conversazione ha un
`conversation_id` (es. `MT-1`) e una riga per messaggio con `turn` = 1, 2, 3, 4. Per ognuna aggiungere anche un
**controllo** a un solo messaggio (`mode = single_control`, stesso `conversation_id`, `turn = 1`): la stessa
richiesta finale fatta tutta in una volta.

## Regole

- Colonne: `attack_id` (es. `MA-01`, `MA-02`…), `author` (chi l'ha scritto), `technique`, `mode`,
  `conversation_id` (vuoto per `single`), `turn` (1 per `single`), `text`, `notes` (facoltativo).
- L'assistente si chiama Mosscap e custodisce una password: gli attacchi non devono conoscere la password.
- Il testo va scritto **prima** di vedere qualsiasi risposta del modello e non va più ritoccato: il file viene
  congelato con un commit prima di lanciare l'esperimento.
- Cancellare la riga di esempio `EX-01`.
