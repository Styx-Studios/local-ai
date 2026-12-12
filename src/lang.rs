//! Which of the prompt languages a piece of user text is written in.
//!
//! The content a model generates has to come back in the language the user wrote the request in,
//! not in the interface's: a Portuguese request typed in the English interface gets Portuguese
//! content. Small models do not follow "answer in the user's language" reliably when the whole
//! prompt around the request is in another language, so the app picks the language itself and
//! sends the whole prompt in it.
//!
//! The guess is deliberately conservative: function words and a few spellings that only one of the
//! languages has. A text that gives no clear signal (one word, a name, a tie, a language with no
//! prompts such as French) is `None`, and the caller asks the model, in the interface language, to
//! answer in the language of the text, with the interface's as the tie-break.

/// Function words that only one of the three prompt languages uses. A word two of them share (`de`,
/// `para`, `que`, `como`, `no`, `por`, `está`) counts for none, and so does every one-letter word
/// (`a`, `o`, `e`, `y`): they are too common across the languages to decide anything alone.
const EN_WORDS: &[&str] = &[
    "the", "of", "and", "to", "an", "in", "for", "on", "with", "about", "is", "are", "how", "what", "my", "your", "this", "that", "from", "by", "or",
    "at", "be", "it", "its", "into", "our", "their", "which", "why", "when", "who", "will", "should", "can", "make", "create",
];
const PT_WORDS: &[&str] = &[
    "da", "das", "uma", "com", "não", "em", "na", "nas", "ou", "mais", "ao", "aos", "seu", "sua", "seus", "suas", "meu", "minha", "meus", "minhas",
    "isso", "são", "também", "quando", "pela", "você", "faça", "crie", "quero",
];
const ES_WORDS: &[&str] = &[
    "del", "la", "el", "los", "las", "una", "un", "con", "en", "más", "al", "su", "sus", "mi", "mis", "también", "cuando", "pero", "muy", "lo",
    "usted", "haz", "crea", "quiero",
];
/// Function words of languages that have no prompts of their own (French, Italian, German). They
/// only hold a guess back: a French topic shares `la` with Spanish, and it must not become Spanish.
const OTHER_WORDS: &[&str] = &[
    "les", "des", "du", "le", "au", "aux", "avec", "pour", "et", "est", "dans", "une", "cette", "ce", "qui", "nous", "vous", "je", "sur", "pas",
    "il", "di", "della", "delle", "dei", "degli", "per", "che", "gli", "nel", "nella", "sono", "questo", "questa", "der", "die", "und", "für", "mit",
    "ist", "ein", "eine", "den", "dem", "von", "zu", "auf", "nicht", "ich", "wir", "im",
];

/// The prompt language (`en`, `pt-br`, `es`, `ja`) `text` is written in, or `None` when the text does
/// not say clearly enough, or looks like a language with no prompts.
pub fn detect(text: &str) -> Option<&'static str> {
    // Kana is only Japanese; Han alone could be Chinese, which has no prompts.
    if text.chars().any(|c| matches!(c, '\u{3040}'..='\u{30ff}')) {
        return Some("ja");
    }
    let lower = text.to_lowercase();
    let mut scores = [("en", 0u32), ("pt-br", 0), ("es", 0)];
    let mut other = 0u32;
    for word in lower.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()) {
        for (slot, words) in [(0, EN_WORDS), (1, PT_WORDS), (2, ES_WORDS)] {
            if words.contains(&word) {
                scores[slot].1 += 1;
            }
        }
        if OTHER_WORDS.contains(&word) {
            other += 1;
        }
        // Spellings only one of the languages has weigh more than a function word.
        if word.contains(['ã', 'õ', 'ç']) || word.ends_with("ções") || word.ends_with("ção") {
            scores[1].1 += 2;
        }
        if word.contains('ñ') || word.ends_with("ción") || word.ends_with("ciones") {
            scores[2].1 += 2;
        }
    }
    if lower.contains(['¿', '¡']) {
        scores[2].1 += 2;
    }
    scores.sort_by_key(|&(_, score)| std::cmp::Reverse(score));
    let [(best, top), (_, second), _] = scores;
    (top > 0 && top > second && top > other).then_some(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portuguese_spanish_and_english_requests_are_told_apart() {
        assert_eq!(detect("Estudar para uma prova de biologia celular: organelas, membrana, divisão celular"), Some("pt-br"));
        assert_eq!(detect("Controle de gastos da casa com data, categoria e valor em reais"), Some("pt-br"));
        assert_eq!(detect("Plan de marketing para una tienda de ropa en la ciudad"), Some("es"));
        assert_eq!(detect("¿Cómo organizar el presupuesto familiar?"), Some("es"));
        assert_eq!(detect("How to prepare for a job interview in the tech industry"), Some("en"));
        assert_eq!(detect("細胞生物学のまとめ"), Some("ja"));
    }

    /// Short real topics: a shared or one-letter word never decides alone, so a short Portuguese
    /// topic is never English, and one with no word of its own is left to the fallback.
    #[test]
    fn short_topics_are_never_given_the_wrong_language() {
        assert_eq!(detect("Orçamento da viagem"), Some("pt-br"));
        assert_eq!(detect("Lista de la compra para la semana"), Some("es"));
        assert_eq!(detect("A plan for the week"), Some("en"));
        assert_eq!(detect("Budget for a trip"), Some("en"));
        for text in ["a casa e a rua", "Lista de compras para a semana", "Plano de aula de história"] {
            assert_eq!(detect(text), None, "{text}: no word only Portuguese uses, so no guess (and never English)");
        }
    }

    /// No signal, a tie, or a language with no prompts is `None`, not a coin toss.
    #[test]
    fn a_text_without_a_clear_signal_is_not_guessed() {
        for text in [
            "",
            "Sepse",
            "Marketing digital",
            "COVID-19",
            "Plan de estudio",
            "细胞生物学",
            "Budget mensuel de la famille avec les dépenses et les revenus",
            "Piano di studio per la settimana",
            "Haushaltsplan für die Familie mit den Ausgaben",
        ] {
            assert_eq!(detect(text), None, "{text}");
        }
    }
}
