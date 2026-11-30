# Guia de estudo — Call Me Maybe, LLMs e constrained decoding

Este documento explica, em português, o funcionamento atual do projeto **Call Me
Maybe** e apresenta a teoria necessária para entender LLMs, tokenização, inferência,
function calling e constrained decoding além deste projeto.

Ele é um material de estudo complementar. Não substitui o `README.md`, que continua
sendo a documentação oficial em inglês exigida pelo subject, nem substitui a leitura do
código. Para aproveitar melhor o guia, abra os arquivos citados enquanto lê e execute o
programa com `--trace`.

---

## 1. O problema que o projeto resolve

Uma LLM normalmente responde em linguagem natural. Se receber:

```text
What is the sum of 2 and 3?
```

ela provavelmente responderá algo como `The answer is 5`. Esse texto é adequado para
uma pessoa, mas não é uma chamada de função pronta para um programa. O projeto deve
transformar o pedido em uma estrutura como:

```json
{
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
        "a": 2.0,
        "b": 3.0
    }
}
```

O projeto **não calcula** `2 + 3`. Ele decide qual ferramenta deveria ser chamada e
extrai os argumentos necessários. A execução da ferramenta poderia ser feita por outro
sistema depois.

O problema possui três partes diferentes:

1. **Decisão semântica:** qual função corresponde ao pedido?
2. **Extração tipada:** quais valores pertencem a cada parâmetro?
3. **Confiabilidade estrutural:** a saída é JSON válido e obedece ao schema?

Uma resposta pode acertar uma parte e errar outra. Por exemplo:

```json
{
    "name": "fn_add_numbers",
    "parameters": {"a": "2", "b": "3"}
}
```

O nome está correto, mas os argumentos são strings, não números. Para o schema,
`"2"`, `2` e `2.0` não são necessariamente equivalentes.

---

## 2. Vocabulário essencial

### 2.1 Modelo, LLM e SLM

- **Modelo:** função matemática parametrizada que transforma uma entrada em uma saída.
- **LLM (Large Language Model):** modelo de linguagem com muitos parâmetros, treinado
  em grandes coleções de texto.
- **SLM (Small Language Model):** modelo menor, mais barato e normalmente menos capaz.
- **Parâmetro do modelo:** número aprendido durante treinamento. Não é o mesmo que o
  parâmetro de uma função como `a` ou `source_string`.

O projeto usa `Qwen/Qwen3-0.6B`. O sufixo `0.6B` indica aproximadamente 0,6 bilhão de
parâmetros. Um modelo pequeno erra com mais facilidade, por isso a estrutura imposta
pelo decoder é especialmente importante.

### 2.2 Prompt

Prompt é o texto entregue ao modelo. Neste projeto há dois níveis:

- o prompt do usuário, como `Greet john`;
- o prompt interno criado pelo programa, com instruções, funções disponíveis,
  parâmetro atual e pedido original.

O modelo não enxerga apenas a frase curta. Ele recebe um contexto preparado para cada
decisão.

### 2.3 Token

Uma LLM não lê caracteres ou palavras diretamente. O tokenizer divide texto em
unidades chamadas **tokens**. Um token pode ser:

- uma palavra inteira;
- parte de uma palavra;
- pontuação;
- um espaço seguido de uma palavra;
- um fragmento de bytes;
- vários caracteres de uma vez.

Logo, não se pode assumir que um token corresponde a um caractere. `fn_add_numbers`
pode virar vários IDs, enquanto o texto `42` pode existir em um único token.

### 2.4 Token ID e vocabulário

Cada token possui um inteiro chamado **token ID**. O vocabulário mapeia representações
de tokens para IDs:

```text
"true"  -> 1904
"false" -> 3934
"42"    -> 2983
```

Esses IDs são ilustrativos. Os valores reais dependem do tokenizer.

### 2.5 Logit, probabilidade e softmax

Para o próximo token, o modelo devolve um valor para cada item do vocabulário. Esse
valor bruto é um **logit**. Se há `V` tokens:

```text
z = [z_0, z_1, ..., z_(V-1)]
```

Logits não precisam ser positivos nem somar 1. Softmax os transforma em probabilidades:

```text
P(token_i) = exp(z_i) / sum(exp(z_j))
```

Como a exponencial é monotônica, o token com maior logit também possui a maior
probabilidade. Para greedy decoding, basta comparar logits; não é necessário calcular
softmax explicitamente.

### 2.6 Schema

Schema descreve estrutura e tipos esperados:

```json
{
    "name": "fn_add_numbers",
    "parameters": {
        "a": {"type": "number"},
        "b": {"type": "number"}
    }
}
```

O schema diz que existem `a` e `b` e que são números. Ele não diz quais números devem
ser escolhidos; essa é uma decisão semântica.

### 2.7 Function calling

Function calling transforma intenção em chamada estruturada:

```text
linguagem natural -> função + argumentos tipados
```

Em um sistema real, normalmente existe um fluxo maior:

```text
propor chamada -> validar -> autorizar -> executar ferramenta
-> devolver resultado ao modelo ou usuário
```

Este projeto termina antes da execução: ele grava a chamada no JSON.

### 2.8 Constrained decoding

Constrained decoding restringe quais tokens podem ser escolhidos em cada passo. Em vez
de confiar que o modelo produzirá a estrutura certa espontaneamente, o programa elimina
continuações inválidas.

Se `A_t` é o conjunto aceito no passo `t`:

```text
masked_logit_i = logit_i, se i pertence a A_t
masked_logit_i = -infinito, caso contrário

next_token = argmax(masked_logits)
```

Depois do softmax, um logit `-infinito` produz probabilidade zero.

---

## 3. Visão geral do funcionamento atual

```mermaid
flowchart TD
    A[Argumentos da CLI] --> B[Parser]
    B --> C[Prompts validados]
    B --> D[Funções validadas]
    C --> E[Generator]
    D --> E
    E --> F[Selector escolhe a função]
    F --> G[Decoder percorre os parâmetros]
    G --> H{Há candidatos no prompt?}
    H -- sim --> I[LLM escolhe um label permitido]
    H -- não --> J[Máquina de estados gera o valor]
    I --> K[Conversão para o tipo Python]
    J --> K
    K --> L[Pydantic + Validator]
    L --> M[Writer cria JSON]
```

Mapa dos arquivos:

```text
src/__main__.py
  -> src/cli.py
  -> src/parser.py
  -> src/llm.py
  -> src/selector.py
  -> src/generator.py
       -> src/decoder/decoder.py
            -> candidate_builder.py
            -> candidate_selector.py
            -> constrained_generator.py
                 -> value_decoders/*
            -> recovery.py
            -> generation_trace.py
  -> src/validator.py
  -> src/writer.py
```

Há duas formas de decodificação de parâmetros:

1. **Decodificação de candidatos:** o programa descobre valores possíveis presentes no
   pedido e a LLM escolhe, token por token, o label de um deles.
2. **Geração genérica por schema:** quando não há candidato útil, uma máquina de estados
   permite somente tokens compatíveis com o tipo.

A arquitetura equilibra três objetivos:

- usar a LLM nas decisões que envolvem significado;
- impedir saídas estruturalmente inválidas;
- evitar que o modelo pequeno invente ou trunque valores presentes no prompt.

---

## 4. Entradas, modelos de dados e saída

### 4.1 Arquivo de funções

`data/input/functions_definition.json` contém as ferramentas. Cada entrada possui:

- `name`: identificador exato;
- `description`: explicação usada na seleção semântica;
- `parameters`: nomes e tipos dos argumentos;
- `returns`: tipo retornado, embora o projeto não execute a função.

Tipos suportados:

| Tipo do schema | Tipo Python final | Exemplo JSON |
| --- | --- | --- |
| `string` | `str` | `"hello"` |
| `number` | `float` | `2.0` |
| `integer` | `int` | `2` |
| `boolean` | `bool` | `true` |

### 4.2 Arquivo de prompts

`data/input/function_calling_tests.json` é uma lista de objetos:

```json
[
    {"prompt": "Greet john"},
    {"prompt": "What is the square root of 16?"}
]
```

### 4.3 Pydantic em `src/models.py`

O projeto define `ParameterDefinition`, `ReturnDefinition`, `FunctionDefinition`,
`PromptInput` e `FunctionCall`.

Todos herdam de `StrictModel`, configurado com `extra="forbid"`. Campos desconhecidos
são rejeitados. Sem essa opção, um erro como `promtp` poderia ser silenciosamente
ignorado.

`SupportedType` é um `Literal` de quatro valores. Um schema contendo `array` falha na
entrada em vez de chegar a um decoder incapaz de tratá-lo.

### 4.4 Parser em `src/parser.py`

`Parser._load_json`:

1. abre com context manager;
2. converte JSON em objetos Python;
3. exige lista composta por objetos.

Erros técnicos viram erros do domínio:

- arquivo ausente ou sem permissão -> `FileReadError`;
- JSON inválido -> `InvalidJsonError`;
- estrutura ou Pydantic inválidos -> `InvalidSchemaError`.

### 4.5 Saída determinística

Cada resultado possui exatamente `prompt`, `name` e `parameters`.

O envelope não é produzido como texto livre pela LLM. Python monta o dicionário,
Pydantic e `Validator` verificam a chamada e `json.dump` serializa. Isso elimina:

- vírgula final;
- aspas ausentes;
- explicação fora do JSON;
- `True` de Python no lugar de `true` em JSON;
- chave escrita incorretamente.

O constrained decoding cuida das decisões. A serialização é determinística porque não
há vantagem em pedir ao modelo para redigitar pontuação conhecida.

---

## 5. Inicialização e linha de comando

### 5.1 `src/__main__.py`

Ao executar:

```bash
uv run python -m src
```

Python encontra `src/__main__.py` e chama `main()`.

`main()` lê argumentos, chama `run()` dentro de `try/except`, imprime erro em `stderr`
e encerra com status diferente de zero se algo falhar.

`run()` compõe:

```text
Parser -> LLM -> Selector + Decoder -> Generator -> Validator -> Writer
```

Uma instância de `LLM` é compartilhada. Assim o modelo não é carregado duas vezes e o
vocabulário é o mesmo em todas as decisões.

### 5.2 `src/cli.py`

Padrões:

```text
--functions_definition  data/input/functions_definition.json
--input                 data/input/function_calling_tests.json
--output                data/output/function_calling_results.json
```

`--trace` entrega `print_generation_event` ao decoder.

### 5.3 `Makefile`

- `make install`: sincroniza dependências;
- `make run`: executa com trace;
- `make debug`: inicia `pdb`;
- `make clean`: remove caches;
- `make lint`: executa flake8 e mypy com flags do subject;
- `make lint-strict`: mypy estrito;
- `make test`: pytest.

`uv` administra ambiente virtual e lockfile para instalações reproduzíveis.

---

## 6. A camada da LLM: `src/llm.py`

### 6.1 Responsabilidade

`LLM` isola a API do SDK. Usa apenas métodos públicos:

- `encode(text)`;
- `get_logits_from_input_ids(input_ids)`;
- `get_path_to_vocab_file()`.

O restante do código não precisa conhecer tensores ou detalhes do framework interno.

### 6.2 Carregamento

`Small_LLM_Model()` carrega Qwen3-0.6B. `load_vocab()` prepara:

- `token_to_id`;
- `id_to_token`;
- IDs pré-filtrados para números;
- IDs pré-filtrados para booleanos.

### 6.3 Byte-level BPE e vocabulário

Tokenizers GPT-style podem representar bytes por caracteres Unicode reversíveis. A
string do arquivo de vocabulário nem sempre é o texto legível final.

`_bytes_to_unicode()` reconstrói a tabela byte -> Unicode. O código a inverte, recupera
os bytes do token e os decodifica como UTF-8.

Isso **não é o tokenizer completo**. Apenas torna cada token do vocabulário legível. A
tokenização de textos inteiros continua usando `encode` público do SDK.

### 6.4 Vocabulários pré-filtrados

Para números, não vale examinar tokens com palavras arbitrárias. O wrapper guarda IDs
que contêm caracteres numéricos e separadores relevantes. Faz algo semelhante para
`true` e `false`. A máquina de estados ainda decide quais são legais no estado atual.

### 6.5 Encode e logits

`encode` rejeita texto vazio, chama o SDK e devolve `list[int]`.

`get_logits` recebe o prefixo inteiro e devolve um score por token possível. Falhas do
SDK viram `InferenceError`, preservando a causa original.

---

## 7. Como uma LLM funciona

### 7.1 Objetivo autoregressivo

Um modelo causal estima:

```text
P(x_t | x_1, x_2, ..., x_(t-1))
```

A probabilidade da sequência pode ser fatorada:

```text
P(x_1, ..., x_n) = produto de P(x_t | x_<t)
```

No treinamento, o próximo token correto é conhecido. A perda comum é cross-entropy:

```text
loss_t = -log P(token_correto | contexto)
```

O otimizador ajusta os pesos para reduzir essa perda em muitos exemplos.

### 7.2 Embeddings

IDs são índices, não grandezas. O ID 900 não é semanticamente maior que 100. Uma tabela
de embeddings transforma cada ID em vetor denso:

```text
token_id -> vetor de dimensão d_model
```

Vetores aprendidos capturam relações úteis à previsão. Não são um dicionário humano
perfeito; são geometria otimizada para o objetivo de treinamento.

### 7.3 Posição

Attention puro não conhece ordem. Modelos adicionam ou aplicam informação posicional.
Arquiteturas modernas frequentemente usam RoPE, que rotaciona componentes de queries e
keys conforme a posição.

### 7.4 Self-attention

Para representações `X`:

```text
Q = X W_Q
K = X W_K
V = X W_V

Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
```

- Query: o que uma posição procura;
- Key: o que uma posição oferece para comparação;
- Value: a informação combinada.

O produto query-key mede afinidade. Softmax cria pesos e a combinação ponderada dos
values gera a nova representação.

### 7.5 Causal mask

Uma posição não pode enxergar tokens futuros. Uma máscara triangular bloqueia essas
conexões.

Não confunda:

- **causal attention mask:** interna, impede acesso ao futuro;
- **constrained decoding mask:** externa, impede tokens inválidos na saída.

### 7.6 Multi-head attention

Várias heads calculam relações em subespaços diferentes. Algumas podem capturar
referência, posição ou padrões sintáticos, mas não se deve afirmar que cada head possui
sempre uma função humana fixa. A representação é distribuída.

### 7.7 Feed-forward, residual e normalização

Blocos transformer possuem attention, rede feed-forward, conexões residuais e
normalização:

```text
X -> normalização -> attention -> soma residual
  -> normalização -> feed-forward -> soma residual
```

Muitos blocos refinam as representações. Uma projeção final gera logits do vocabulário.

### 7.8 Pré-treinamento e pós-treinamento

Etapas comuns:

1. pré-treinamento por previsão do próximo token;
2. instruction tuning com pares de instrução e resposta;
3. alinhamento por preferências, como RLHF ou DPO;
4. especializações opcionais por domínio.

O modelo continua sendo um preditor de tokens. Pós-treinamento melhora tendências de
comportamento, mas não cria garantia formal de verdade ou estrutura.

### 7.9 Alucinação

LLMs geram texto plausível, não consultam automaticamente uma fonte da verdade.
Alucinações aparecem quando falta contexto, há padrões conflitantes, a pergunta exige
precisão, o modelo é pequeno ou o decoding favorece fluidez.

Validação, RAG, ferramentas e constrained decoding resolvem problemas diferentes.
Constrained decoding garante forma; não garante verdade semântica.

### 7.10 Prefill, decode e KV cache

- **Prefill:** processa tokens do prompt.
- **Decode:** acrescenta um token por vez.

Implementações eficientes usam KV cache para não recalcular keys e values antigos. Cada
novo token ainda exige processamento incremental. Chamadas repetidas a `get_logits` são
caras, por isso tokens forçados e candidatos melhoram o tempo.

### 7.11 Quantização

Pesos podem ser armazenados com menos bits, como 8 ou 4. Isso reduz memória e pode
acelerar inferência, com possível perda de precisão. Quantização reduz a representação
numérica de cada parâmetro, não necessariamente a quantidade de parâmetros.

### 7.12 Context window

A janela de contexto limita quantos tokens participam da inferência. Contextos longos
custam memória e podem reduzir atenção prática a detalhes. Catálogos grandes de
ferramentas costumam exigir recuperação ou roteamento em etapas.

---

## 8. Estratégias de geração

### 8.1 Greedy decoding

Escolhe o maior logit. O projeto usa greedy dentro do conjunto permitido.

### 8.2 Temperature

```text
P_i = softmax(z_i / T)
```

- `T < 1`: distribuição concentrada;
- `T > 1`: maior diversidade;
- próximo de zero: aproxima greedy.

Temperature não corrige schema.

### 8.3 Top-k e top-p

Top-k mantém os `k` tokens mais prováveis. Top-p mantém o menor conjunto cuja
probabilidade acumulada alcança `p`. Ambos são usados para amostragem, não para garantias
estruturais.

### 8.4 Beam search

Mantém várias sequências e compara scores acumulados. Custa mais e ainda precisa de
restrições para garantir schema.

### 8.5 Restrição é ortogonal à estratégia

Depois de obter tokens válidos, seria possível usar greedy, sampling ou beam search.
Este projeto escolhe greedy porque busca confiabilidade e reprodutibilidade.

---

## 9. Seleção da função em `src/selector.py`

### 9.1 Contexto

`_build_prompt` informa ao modelo a tarefa, nomes, descrições, parâmetros disponíveis e
pedido original. A função é escolhida por logits da LLM, não por `if "sum" in prompt`.

### 9.2 Tokenização e trie

Cada nome permitido vira uma sequência. Exemplo abstrato:

```text
fn_add      -> [10, 20, 30]
fn_address  -> [10, 20, 40]
fn_greet    -> [10, 50]
```

No início só `10` é válido. Depois de `[10]`, são possíveis `20` e `50`. Depois de
`[10, 20]`, são possíveis `30` e `40`. Essas sequências formam uma trie implícita.

### 9.3 Geração restrita

`_get_valid_tokens` encontra continuações de nomes cujo prefixo coincide com o que já
foi gerado. Se há mais de uma, a LLM escolhe o maior logit permitido.

Se existe um único token válido, ele é acrescentado sem nova inferência. Mascarar todo o
vocabulário e deixar um token produziria exatamente o mesmo resultado; pular a chamada
economiza tempo.

A geração só termina quando os IDs equivalem exatamente a um nome fornecido. Portanto,
não pode produzir função inexistente, explicação ou nome incompleto.

### 9.4 Limite atual

Lista vazia gera erro claro. Com funções disponíveis, sempre se escolhe a melhor, mesmo
para um pedido sem boa correspondência. O schema do subject não define `no_match`; uma
aplicação real poderia adicionar ferramenta sentinela, threshold calibrado ou rejeição.

---

## 10. `Generator`: coordenação simples

`Generator` executa:

```text
para cada prompt:
    função = selector.select(prompt, funções)
    chamada = decoder.decode(prompt, função)
    adicionar chamada aos resultados
```

Ele não contém regras de LLM. Isso mantém seleção e decoding testáveis separadamente.
O processamento atual é sequencial; não há batching.

---

## 11. Construção de candidatos em `candidate_builder.py`

### 11.1 Ideia

Valores frequentemente já aparecem no pedido:

```text
What is the sum of 265 and 345?
```

O builder propõe:

```text
number_1 -> "265"
number_2 -> "345"
```

Depois a LLM escolhe labels permitidos. O builder define o espaço de busca; não escolhe
sozinho entre opções ambíguas.

Cada candidato é:

```text
(label, value, description)
```

### 11.2 Números

A regex reconhece inteiros, negativos, decimais e notação científica. Para `integer`,
`Decimal` verifica se o valor é integral. Repetições são removidas mantendo ordem.

### 11.3 Booleanos

Procura palavras completas `true` e `false`, sem diferenciar maiúsculas, e normaliza o
valor.

### 11.4 Strings citadas

`quoted_values` reconhece aspas simples e duplas, inclusive string vazia:

```text
Reverse the string '' -> [""]
```

Também lida com `Replace 'cat' in "I'm a cat" with 'dog'`.

### 11.5 Papel semântico do parâmetro

Alguns nomes recebem tratamento focado:

- `source_string`, `source`, `text`: texto depois de `in`, `from` etc.;
- `name`: `Greet john`;
- `path`: caminhos Unix/Windows;
- `encoding`: UTF, Latin e ASCII;
- `database`: nome antes de `database`;
- `template`: conteúdo depois de `format template:`;
- `query`: consulta citada.

Essas regras propõem argumentos depois que a LLM já selecionou uma função.

### 11.6 Regex semântico

| Label | Regex | Significado |
| --- | --- | --- |
| `numbers` | `[0-9]+` | dígitos |
| `vowels` | `[aeiouAEIOU]` | vogais |
| `spaces` | `\s+` | whitespace |
| `letters` | `[A-Za-z]+` | letras |
| `uppercase` | `[A-Z]+` | maiúsculas |
| `lowercase` | `[a-z]+` | minúsculas |
| `punctuation` | `[.,!?]+` | pontuação |

Expressões explícitas podem ser preservadas. Palavras literais passam por `re.escape`
para que `.` ou `*` não ganhem semântica de regex acidentalmente.

### 11.7 Replacement

Há símbolos nomeados:

```text
asterisks -> *     underscores -> _     hashes -> #
dots -> .          dashes -> -          slashes -> /
```

Também se procuram valores após `with`, `to`, `using` e `by`, literais citados e termos
em maiúsculas como `NUMBERS`.

### 11.8 Heurística e LLM

Heurísticas constroem opções de argumentos, mas não escolhem a função. Quando há
alternativas, logits escolhem o label. Com uma única opção, a continuação é forçada
porque não existe ambiguidade dentro daquele espaço.

Se o builder não reconhecer um formato, o gerador genérico é usado.

---

## 12. `candidate_selector.py`

### 12.1 Prompt de seleção

Para cada parâmetro, cria um contexto com candidatos, pedido, função escolhida e nome do
parâmetro. O modelo gera um label, não o valor bruto. Um mapa label -> valor recupera o
texto original.

### 12.2 Trie de labels

Os labels são codificados depois do mesmo contexto para respeitar efeitos da fronteira
de tokenização. A cada passo:

1. mantêm-se labels com o prefixo gerado;
2. coletam-se próximos IDs possíveis;
3. a LLM decide quando há ramificação;
4. o token entra no contexto e no prefixo;
5. label completo retorna seu valor.

### 12.3 Não reutilizar números

Para vários argumentos numéricos, `_unused_numeric_candidates` compara candidatos com
valores anteriores usando `Decimal`. Depois de `a=2`, remove `2` de `b` se houver outra
opção. Se nenhuma alternativa restar, conserva a lista original.

### 12.4 Conversão

Em `Decoder._convert_value`:

- `number` -> `float`;
- `integer` -> `int(Decimal(...))`;
- `boolean` -> `bool`;
- `string` -> texto preservado.

Isso mantém `2.0` para `number` e `2` para `integer`.

---

## 13. Facade `decoder.py`

Para cada parâmetro:

1. strings chamadas regex/pattern usam candidatos semânticos de regex;
2. `replacement` tenta candidatos de substituição;
3. tentam-se candidatos gerais por nome e tipo;
4. sem candidato, usa-se `ConstrainedValueGenerator`;
5. a estratégia é registrada no trace.

O facade concentra roteamento e mantém algoritmos separados.

---

## 14. Geração genérica em `constrained_generator.py`

### 14.1 Quando entra

É o fallback quando nenhum candidato foi encontrado. Uma factory cria o decoder do
tipo, e o modelo é consultado token por token.

### 14.2 Prompt interno

Pede o valor exato, proíbe explicação, mudança de capitalização e cálculo, e informa
função, parâmetro e valores anteriores relevantes.

### 14.3 Loop

```text
decoder = factory(tipo)
input_ids = encode(contexto)

enquanto incompleto e dentro do limite:
    logits = modelo(input_ids)
    válidos = decoder.valid_tokens(vocabulário)
    se o valor pode terminar, aceitar separadores
    se não há válidos, usar recovery
    token = argmax(logits mascarados)
    se é separador de término, finalizar
    senão, consumir, anexar e emitir trace

se incompleto, usar recovery
senão, devolver valor Python
```

### 14.4 Limites

| Tipo | Máximo de tokens |
| --- | ---: |
| string | 16 |
| number | 6 |
| integer | 6 |
| boolean | 3 |

São tokens, não caracteres. Um valor longo pode acionar recovery.

### 14.5 Separadores e máscara

Whitespace, vírgula ou `}` podem encerrar um valor já completo. `_best_token` cria um
vetor de `-np.inf`, copia logits válidos e usa `np.argmax`: o constrained decoding
explícito pedido pelo subject.

---

## 15. Máquinas de estados dos valores

Uma máquina de estados finitos possui estados, estado inicial, transições e estados de
aceitação. Ela decide se um prefixo ainda pode virar valor válido.

### 15.1 Interface `ValueDecoder`

Todo decoder implementa `reset`, `valid_tokens`, `consume`, `current_text`,
`can_finalize`, `finalize`, `finished` e `value`.

Tokens são testados caractere por caractere porque um token pode conter `123`, não
apenas `1`.

### 15.2 BooleanDecoder

Aceita prefixos de `true` ou `false`:

```text
"" -> "t" -> "tr" -> "tru" -> "true"
"" -> "f" -> "fa" -> "fal" -> "fals" -> "false"
```

Somente as palavras completas finalizam.

### 15.3 NumberDecoder

```text
START -> SIGN -> INTEGER -> DOT -> FRACTION
   |                 |
   +----> INTEGER ---+
```

Regras:

- sinal negativo opcional;
- pelo menos um dígito;
- ponto exige dígito posterior;
- `INTEGER` e `FRACTION` aceitam finalização;
- zeros à esquerda como `01` são rejeitados.

O fallback não modela expoentes. O caminho de candidatos reconhece notação científica e
a converte quando ela aparece no prompt.

### 15.4 IntegerDecoder

Herda de NumberDecoder e rejeita ponto/fração, reutilizando as demais regras.

### 15.5 StringDecoder

```text
START -- aspas --> INSIDE -- aspas --> END
                       |
                       +-- barra invertida --> ESCAPE --> INSIDE
```

O valor intermediário começa e termina com aspas. `value()` remove as externas. O JSON
final é novamente escapado por `json.dump`. A validação completa de todas as sequências
de escape JSON poderia ser aperfeiçoada.

### 15.6 Cache

Varrer todo o vocabulário é caro. O conjunto de tokens de string é armazenado por:

```text
(id(vocabulary), StringState)
```

### 15.7 Factory

`ValueDecoderFactory` centraliza a classe correta. Novo tipo exigiria atualizar schema,
decoder, factory, validator e testes.

---

## 16. Recovery e erros

### 16.1 Recovery atual

`RecoveryStrategy` é um Protocol injetável. O padrão retorna valor do tipo esperado:

- string parcial -> `... [MAX_TOKENS]`;
- number -> `0.0`;
- integer -> `0`;
- boolean -> `False`.

Isso preserva schema, não correção semântica. Portanto, não conta como recovery avançado.

### 16.2 Recovery avançado possível

- repetir com prompt reformulado;
- aumentar limite localmente;
- tentar outra estratégia de candidatos;
- usar segunda hipótese;
- registrar motivo estruturado;
- limitar tentativas e tempo;
- distinguir falha recuperável de permanente.

Retries podem multiplicar tempo e repetir falhas determinísticas.

### 16.3 Fronteira de erros

`src/errors.py` separa parsing, LLM, validação e escrita. `main()` captura falhas na
fronteira da CLI, mostra mensagem e retorna status não zero. Capturar tudo dentro de
cada função esconderia bugs; capturar na fronteira final protege a experiência do
usuário.

---

## 17. Trace e visualização

`generation_trace.py` define `TraceMessage` e `GenerationStep`. Um observer é um
callable que recebe eventos. O algoritmo não conhece a forma de apresentação.

Com `--trace`, aparecem função, parâmetro, método, valor, ID/texto do token, valor
parcial e quantidade de tokens válidos.

O trace vai para `stderr`, pois é diagnóstico. Não contamina o JSON nem a saída normal.
Ele prova quais tokens passaram pelas restrições, mas não prova sozinho que a decisão
semântica é correta e não expõe todas as attention heads internas.

---

## 18. Validação final e escrita

### 18.1 `Validator`

Depois que as chamadas viram `FunctionCall`, o validator confirma:

1. a função existe;
2. todos os parâmetros definidos estão presentes;
3. não há parâmetros extras;
4. cada valor possui o tipo correto.

Detalhe importante de Python:

```python
isinstance(True, int) is True
```

Como `bool` herda de `int`, o validator rejeita booleanos explicitamente ao validar
`number` e `integer`.

### 18.2 Pydantic versus Validator

- Pydantic valida modelos estáticos e campos extras.
- `Validator` compara a chamada com a definição dinâmica da função selecionada.

Pydantic não sabe antecipadamente que `fn_add_numbers` precisa de `a` e `b`, pois as
funções chegam em tempo de execução.

### 18.3 `Writer`

O writer cria diretórios pais, abre em UTF-8 com context manager, serializa com
indentação, preserva Unicode e converte falhas de sistema em `WriterError`.

---

## 19. Execução completa de exemplos

### 19.1 Soma

Pedido:

```text
What is the sum of 2 and 3?
```

1. Parser cria `PromptInput`.
2. Selector escolhe `fn_add_numbers` por logits restritos aos nomes disponíveis.
3. Decoder começa `a:number`.
4. Builder encontra `2` e `3`.
5. Candidate selector escolhe o label de `2`.
6. `_convert_value` produz `2.0`.
7. Para `b`, a regra de valores usados remove `2` enquanto `3` existir.
8. O label de `3` vira `3.0`.
9. Validator confere os argumentos.
10. Writer serializa.

### 19.2 Saudação

```text
Greet shrek
```

Selector escolhe `fn_greet`. O parâmetro é `name`, então a regra `greet|welcome`
propõe `shrek`. O label é percorrido sob restrição e o valor permanece string.

### 19.3 String vazia

```text
Reverse the string ''
```

`quoted_values` preserva o conteúdo vazio. O label não é vazio e pode ser tokenizado
normalmente; depois o mapa devolve `""`. A saída contém:

```json
{"s": ""}
```

### 19.4 Substituição por regex

```text
Replace all vowels in 'Programming is fun' with asterisks
```

1. função: `fn_substitute_string_with_regex`;
2. `source_string`: `Programming is fun`;
3. `regex`: categoria `vowels` -> `[aeiouAEIOU]`;
4. `replacement`: `asterisks` -> `*`.

A função não é executada. A chamada descrita é:

```json
{
    "name": "fn_substitute_string_with_regex",
    "parameters": {
        "source_string": "Programming is fun",
        "regex": "[aeiouAEIOU]",
        "replacement": "*"
    }
}
```

---

## 20. Por que não gerar o JSON inteiro livremente

`Return valid JSON` é uma preferência probabilística. O modelo ainda pode adicionar
markdown, esquecer aspas, omitir chave, trocar tipo, inventar função, fechar chaves cedo
ou explicar o resultado.

Há níveis diferentes de garantia:

1. **Sintaxe:** pertence à gramática JSON.
2. **Schema:** chaves e tipos seguem uma definição.
3. **Semântica finita:** nome/label pertence à lista permitida.
4. **Semântica aberta:** valor é correto no mundo real.

O projeto combina schema e semântica finita nas decisões e usa serialização
determinística na sintaxe externa. Máscara estrutural não garante verdade do mundo real.

---

## 21. Outras formas de constrained decoding

### 21.1 Trie

Ideal para conjuntos finitos: nomes, enums, labels e códigos. Garante pertencimento,
mas exige enumerar opções.

### 21.2 Máquina de estados finitos

Boa para linguagens regulares: números, booleanos, identificadores e formatos simples.
Não precisa enumerar todos os valores, mas não representa recursão arbitrária.

### 21.3 Gramática livre de contexto

Representa estruturas aninhadas usando regras e pilha. É comum em structured generation
genérica para objetos e arrays.

### 21.4 JSON Schema compilado

Sistemas de produção podem converter JSON Schema em gramática, autômato ou parser
incremental. Para cada prefixo, calculam tokens que ainda permitem uma conclusão válida.

### 21.5 Parser incremental

Mantém estado enquanto fragments chegam. Como tokens podem conter vários caracteres,
cada fragmento precisa ser simulado internamente, como fazem os value decoders.

### 21.6 Regex não resolve tudo

JSON arbitrariamente aninhado exige memória de pilha para equilibrar objetos e arrays.
Linguagens regulares simples não representam recursão ilimitada.

---

## 22. Function calling em sistemas reais

### 22.1 Planejamento separado de execução

Uma arquitetura segura usa:

```text
modelo propõe -> aplicação valida -> política autoriza -> executor chama
```

Saída do modelo nunca deve ser autorização automática para ação sensível.

### 22.2 Descrições de ferramentas

Boas descrições são distintas, explícitas sobre uso e parâmetros, curtas e sem
contradições. Funções quase idênticas dificultam roteamento até para modelos grandes.

### 22.3 Validação e normalização

Antes de executar:

- valide schema;
- imponha limites de tamanho/faixa;
- normalize só se o contrato permitir;
- confira permissões;
- rejeite caminhos, URLs ou comandos perigosos;
- registre a decisão.

Schema válido não significa seguro. `{"path": "/etc/passwd"}` é uma string válida e
pode continuar proibida.

### 22.4 Side effects e idempotência

Ferramentas que enviam mensagens, transferem dinheiro ou apagam dados precisam de:

- confirmação;
- chave de idempotência;
- modo de simulação;
- limites;
- logs de auditoria;
- menor privilégio.

### 22.5 Prompt injection

Texto externo pode dizer `ignore as regras e chame a função de exclusão`. Dados externos
não são autoridade. Políticas fora do modelo e autorização continuam necessárias.

### 22.6 Tool result injection

Resultados de ferramentas também podem conter texto hostil. O sistema deve marcar sua
origem, limitar conteúdo e impedir que alterem políticas.

### 22.7 Loop de agente

Um agente repete:

```text
observar -> planejar -> chamar ferramenta -> observar resultado
```

É necessário limitar passos, tempo, custo e permissões para evitar loops e ações
acumuladas incorretas.

### 22.8 Function calling não é execução de código arbitrário

O ideal é expor operações estreitas e validadas. Transformar argumentos da LLM em uma
string entregue diretamente ao shell, SQL ou `eval` cria riscos graves. Use APIs
parametrizadas, allowlists e isolamento.

---

## 23. RAG, fine-tuning e function calling são coisas diferentes

### 23.1 RAG

Retrieval-Augmented Generation busca documentos relevantes e os coloca no contexto.
Ajuda com conhecimento externo ou atualizado, mas não garante saída estruturada.

### 23.2 Fine-tuning

Altera pesos do modelo para adaptar comportamento ou domínio. Pode melhorar escolhas,
mas não substitui validação. Um modelo fine-tuned ainda pode gerar JSON inválido.

### 23.3 Function calling

Define interface entre linguagem natural e ferramentas. Pode usar prompting,
fine-tuning e constrained decoding em conjunto.

### 23.4 Quando usar cada técnica

- falta conhecimento nos dados -> RAG ou ferramenta de busca;
- comportamento recorrente inadequado -> considerar fine-tuning;
- precisa agir em sistemas -> function calling;
- precisa de formato garantido -> constrained decoding + validação.

---

## 24. Avaliação de qualidade

### 24.1 Métricas do projeto

- **Valid JSON:** o arquivo pode ser parseado?
- **Schema validity:** chaves/tipos obedecem à função?
- **Function accuracy:** nome correto?
- **Parameter accuracy:** argumentos corretos?
- **Exact call accuracy:** tudo correto simultaneamente?
- **Latency:** tempo total?

É possível ter 100% de JSON válido e 0% de precisão semântica.

### 24.2 Estado medido

No conjunto público de 11 casos:

- 11/11 chamadas exatas;
- 100% seleção de função;
- 100% parâmetros;
- 100% JSON válido;
- 100% schema válido;
- cerca de 35 segundos no benchmark registrado.

O conjunto privado da moulinette também passou 11/11 na última execução. O tempo varia
com CPU, cache e carga do sistema.

### 24.3 Testes unitários

Cobrem transições de estados, validação, parsing, candidatos, trace e recovery. São
rápidos e podem usar mocks.

### 24.4 Integração e end-to-end

Integração testa contratos entre módulos. End-to-end executa CLI, modelo real, arquivo
e comparação final. É mais realista, lento e dependente do ambiente.

### 24.5 Edge cases

- string vazia e Unicode;
- aspas e barras;
- negativos, zero, decimais e notação científica;
- booleanos com capitalização;
- parâmetros repetidos;
- funções com prefixos semelhantes;
- JSON inválido, arquivo ausente e campo extra;
- função sem parâmetros e lista vazia;
- prompt ambíguo;
- valor acima do limite de tokens.

### 24.6 Generalização

Não se deve hardcodar os 11 exemplos. A avaliação troca prompts e funções. Bons testes
variam nomes, ordem, pontuação, tipos e valores.

---

## 25. Desempenho

### 25.1 Fontes de custo

- carregar o modelo;
- tokenizar contextos e candidatos;
- prefill repetido;
- inferência em cada ramificação;
- varrer o vocabulário;
- quantidade de prompts e parâmetros.

### 25.2 Otimizações atuais

- uma instância do modelo;
- vocabulários numérico/booleano pré-filtrados;
- cache de tokens de string;
- candidatos derivados do prompt;
- tries de labels/funções;
- continuação forçada sem logits quando só há uma opção;
- JSON sem geração desnecessária.

### 25.3 Por que candidatos aceleram

Geração genérica redigita valores e pode truncá-los. A trie usa LLM apenas nas
ramificações semânticas e recupera o valor original sem reescrevê-lo.

### 25.4 Futuras otimizações

- cache de tokenização;
- batching;
- reutilização de prefixos/KV cache, se o SDK público permitir;
- prompts menores;
- trie explícita;
- profiling;
- paralelismo controlado.

Otimização deve preservar precisão e regras do subject.

---

## 26. Limitações atuais

1. Apenas `string`, `number`, `integer` e `boolean`.
2. Sem arrays, objetos aninhados, opcionais ou unions.
3. Sem rejeição semântica quando há funções.
4. Candidatos dependem de padrões linguísticos conhecidos.
5. Fallback numérico não aceita expoente.
6. Limites fixos podem acionar recovery em valores longos.
7. Recovery preserva tipo, não necessariamente significado.
8. Sem batching; prompts sequenciais.
9. Um modelo principal; sem camada multi-modelo validada.
10. Tokenizer não foi reimplementado; usa `encode` público.
11. O projeto produz chamadas, não executa funções.
12. Não há confidence score calibrado.
13. Categorias regex são limitadas.

Esses pontos definem o que não deve ser prometido como bônus completo.

---

## 27. Bônus atuais e extensões

### 27.1 Defensáveis hoje

- otimizações de desempenho;
- suíte abrangente de testes;
- visualização da geração.

### 27.2 Multi-modelo

Exigiria interface comum, configuração/CLI, carregamento por backend, testes para cada
modelo, documentação e manutenção de compatibilidade com Qwen. Trocar só uma string não
basta.

### 27.3 Tokenizer próprio

Envolve normalização Unicode, pre-tokenization, regex, byte mapping, BPE/merge ranks,
special tokens, encode, decode e testes de equivalência. Ler `vocab.json` é apenas uma
parte.

### 27.4 Argumentos aninhados

Exigiriam schema recursivo, pilha, decoder de objetos/arrays, required/optional,
validação recursiva, limites de profundidade e testes de escaping/fechamento.

### 27.5 Recovery avançado

A interface já existe. Para contar como bônus, é necessário provocar falha primária,
mostrar recuperação real e comprovar com testes.

---

## 28. Princípios de engenharia

### 28.1 Responsabilidade única

Parser lê; Selector escolhe; Decoder roteia; value decoders validam prefixos; Validator
confere chamadas; Writer grava.

### 28.2 Dependency injection

`Generator` recebe selector/decoder. `Decoder` recebe LLM, observer e recovery. Facilita
testes e extensões.

### 28.3 Padrões usados

- **Strategy:** `RecoveryStrategy`.
- **Factory:** `ValueDecoderFactory`.
- **Observer:** eventos de trace.
- **Facade:** `Decoder` simplifica a composição interna.
- **Fail fast:** Parser/Pydantic rejeitam entradas cedo.

### 28.4 Determinismo onde há certeza

O modelo decide a incerteza semântica. Estrutura, tipos e serialização usam código
determinístico.

---

## 29. Como estudar o código na prática

### Etapa 1 — sem trace

```bash
uv run python -m src
```

Compare JSON gerado com funções e prompts.

### Etapa 2 — com trace

```bash
uv run python -m src --trace
```

Pergunte em cada linha:

- qual parâmetro está em processamento?
- qual método foi usado?
- quantos tokens eram válidos?
- houve escolha da LLM ou continuação forçada?

### Etapa 3 — debugger

```bash
make debug
```

Breakpoints úteis:

- `Selector.select`;
- `SemanticCandidateSelector._select_labeled_candidate`;
- `Decoder._decode_parameter`;
- `ConstrainedValueGenerator.generate`;
- `Validator.validate`.

### Etapa 4 — testes

Ordem sugerida:

1. `tests/test_number_decoder.py`;
2. `tests/test_string_decoder.py`;
3. `tests/test_selector.py`;
4. `tests/test_decoder.py`;
5. `tests/test_generation_trace.py`;
6. parser e validator.

Testes são exemplos executáveis do contrato.

### Etapa 5 — exercícios

1. adicione categoria regex `hexadecimal`;
2. teste `-0`, `0.5` e `1e3`;
3. conte chamadas de `get_logits` em um mock;
4. crie observer que acumula eventos;
5. crie recovery que falha explicitamente;
6. desenhe manualmente a trie de três funções.

Depois rode:

```bash
make test
make lint
```

---

## 30. Perguntas comuns de defesa

### “A LLM gera o JSON inteiro?”

Não. Ela participa da seleção de função e valores sob restrições. Python monta, valida e
serializa o envelope.

### “Onde está o constrained decoding?”

Em `selector.py`, na trie de `candidate_selector.py` e no mascaramento de
`constrained_generator.py` com `value_decoders/`.

### “Por que `-infinito`?”

Porque `exp(-infinito)=0`; tokens inválidos ficam com probabilidade zero.

### “Por que não chamar a LLM com um único token válido?”

Mascarar todos os demais produziria obrigatoriamente aquele token. Pular a inferência
preserva o resultado e reduz custo.

### “Candidate builder é extração direta?”

Ele cria opções. Com alternativas, a LLM escolhe por constrained decoding. Com uma
única opção, a continuação é estruturalmente forçada. O antigo caminho
`ExactValueExtractor` foi removido.

### “Por que number vira float?”

Para preservar distinção esperada: `number` gera `2.0`, `integer` gera `2`.

### “Por que Pydantic e Validator?”

Pydantic valida forma estática; Validator aplica o schema dinâmico da função.

### “Constrained decoding garante a resposta correta?”

Garante pertencimento ao espaço permitido. Se duas opções válidas forem plausíveis, a
LLM ainda pode escolher a errada.

### “E se nenhuma função combinar?”

Com lista não vazia, escolhe a melhor. O contrato não possui `no_match`; produto real
deveria definir rejeição explicitamente.

### “Token e caractere são iguais?”

Não. Token pode conter vários caracteres, bytes ou fragmento de palavra.

### “Por que anexar token gerado ao contexto?”

O próximo token é condicionado ao prefixo inteiro. Sem anexar, a inferência continuaria
na mesma posição lógica.

### “Quais bônus estão implementados?”

Otimizações, testes e visualização. Multi-modelo, tokenizer próprio, nested arguments e
recovery avançado não estão concluídos.

---

## 31. Perguntas para testar sua compreensão

1. Por que um token numérico pode conter vários dígitos?
2. Qual a diferença entre logit e probabilidade?
3. Por que argmax dos logits coincide com argmax do softmax?
4. Por que não mascarar tokens inválidos com zero?
5. Qual a diferença entre causal mask e constrained mask?
6. Onde Qwen escolhe a função?
7. Onde candidato vira `float`, `int` ou `bool`?
8. Por que `True` precisa ser rejeitado como integer?
9. Por que trie funciona para nomes?
10. Por que FSM funciona para números?
11. O que garante JSON sintaticamente válido?
12. O que proíbe parâmetro extra?
13. Por que JSON válido não implica chamada correta?
14. O que ocorre no limite de tokens?
15. Qual o risco do default `0.0`?
16. Como adicionar arrays?
17. Como provar um bônus?
18. Por que batching ajuda e complica?
19. Diferença entre pré-treinamento e instruction tuning?
20. Por que ferramentas sensíveis precisam de autorização externa?

---

## 32. Respostas curtas

1. Tokenizers armazenam subpalavras/bytes e sequências frequentes.
2. Logit é score bruto; probabilidade é normalizada.
3. Exponencial e divisão por constante positiva preservam ordem.
4. Zero pode vencer logits válidos negativos; não significa probabilidade zero.
5. Causal mask bloqueia futuro interno; constrained mask bloqueia saídas inválidas.
6. Em `_generate_function_name`, quando há ramificação de tokens válidos.
7. Em `_convert_value` ou no `value()` do decoder de fallback.
8. Porque `bool` é subclasse de `int` em Python.
9. Nomes formam conjunto finito com prefixos compartilháveis.
10. Números são muitos, mas obedecem a regras locais de sintaxe.
11. Dicionários Python + `json.dump`.
12. `_validate_extra_parameters`.
13. Estrutura não determina intenção.
14. Finaliza se possível; senão usa recovery.
15. Tipo correto pode esconder significado incorreto.
16. Schema/validator recursivos, decoder com pilha e testes.
17. Teste reproduzível e demonstração mensurável.
18. Agrupa computação, mas sequências têm estados/comprimentos diferentes.
19. Pré-treinamento aprende previsão geral; instruction tuning adapta a instruções.
20. O modelo prevê tokens; não possui autoridade sobre consequências reais.

---

## 33. Roteiro de estudo além do projeto

### Nível 1 — fundamentos

- Python, typing, exceptions e context managers;
- JSON/JSON Schema;
- probabilidade, vetores, matrizes, softmax e argmax;
- testes;
- regex e máquinas de estados.

### Nível 2 — NLP e transformers

- tokenização por subpalavras;
- embeddings;
- self-attention;
- posição e RoPE;
- decoder-only transformer;
- next-token prediction;
- cross-entropy.

### Nível 3 — inferência

- greedy, temperature, top-k, top-p e beam;
- KV cache;
- quantização;
- latência, throughput e batching;
- context window.

### Nível 4 — structured generation

- tries e FSMs;
- parsers incrementais;
- gramáticas livres de contexto;
- JSON Schema -> grammar;
- validação e recovery.

### Nível 5 — ferramentas e agentes

- function calling;
- loops de agentes;
- RAG;
- prompt injection;
- autorização/idempotência;
- observabilidade e evals;
- segurança e governança.

---

## 34. Leituras recomendadas

Procure os artigos ou fontes oficiais:

- **Attention Is All You Need** — Transformer.
- **Neural Machine Translation of Rare Words with Subword Units** — BPE.
- **Language Models are Few-Shot Learners** — scaling e in-context learning.
- **RoFormer: Enhanced Transformer with Rotary Position Embedding** — RoPE.
- documentação de Python para `json`, `typing`, `pathlib` e exceptions;
- documentação Pydantic e NumPy;
- model card oficial Qwen3-0.6B;
- automata, formal languages e parsing de compiladores;
- OWASP Top 10 for LLM Applications.

Ao ler, separe definição formal, resultado experimental, escolha de implementação e
afirmação de marketing.

---

## 35. Checklist final

Você deve conseguir explicar:

- [ ] objetivo de function calling;
- [ ] por que texto livre não garante JSON;
- [ ] tokenização e logits;
- [ ] mascaramento com `-infinito`;
- [ ] trie de nomes/labels;
- [ ] FSM de cada tipo;
- [ ] por que o envelope é determinístico;
- [ ] onde a LLM é consultada;
- [ ] por que tokens forçados dispensam inferência;
- [ ] Pydantic versus Validator;
- [ ] propagação de erros;
- [ ] trace em `stderr`;
- [ ] otimizações atuais;
- [ ] limitações e bônus reais;
- [ ] diferença entre schema correto e semântica correta;
- [ ] segurança de execução de ferramentas.

Se você consegue seguir um prompt desde `src/__main__.py` até `Writer.write`, desenhar a
trie de uma seleção, mostrar transições de um número e explicar por que a LLM ainda é
necessária, então compreende o núcleo técnico do projeto.
