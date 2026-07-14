import json
class Decoder:

    def __init__(self, llm: LLM):
        """
        Inicializa o decoder responsável pelo constrained decoding.
        """

        self._llm = llm

        self._json_tokens = {
            "open_object": self._llm.encode("{")[0],
            "close_object": self._llm.encode("}")[0],
            "colon": self._llm.encode(":")[0],
            "comma": self._llm.encode(",")[0],
            "quote": self._llm.encode("\"")[0],
        }

        self._state = STATE_START

        self._current_parameter = None
        self._parameter_index = 0 
        import json


    def decode(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
    ) -> dict:
        """
        Gera os parâmetros da função utilizando constrained decoding.
        """

        # Reinicia o estado do decoder
        self._state = STATE_START
        self._parameter_index = 0
        self._current_parameter = None

        # Constrói o prompt enviado ao modelo
        llm_prompt = self._build_prompt(
            prompt,
            selected_function,
        )

        # Gera o JSON dos parâmetros
        json_text = self._generate_json(
            llm_prompt,
            selected_function,
        )

        # Converte para dicionário Python
        try:
            parameters = json.loads(json_text)
        except json.JSONDecodeError:
            raise ValueError("The decoder generated an invalid JSON.")

        return parameters
    def _generate_json(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
    ) -> str:
        """
        Gera o JSON dos parâmetros utilizando constrained decoding.
        """

        prompt_ids = list(self._llm.encode(prompt))
        generated_ids = []

        input_ids = prompt_ids

        while self._state != STATE_END:

            # Obtém os logits do próximo token
            logits = self._llm.get_logits(input_ids)

            # Descobre quais tokens são permitidos
            valid_tokens = self._get_valid_tokens(
                selected_function
            )

            # Escolhe o melhor token permitido
            next_token = self._select_next_token(
                logits,
                valid_tokens,
            )

            # Adiciona o token gerado
            generated_ids.append(next_token)

            # Atualiza o estado da FSM
            self._update_state(
                next_token,
                selected_function,
            )

            # Atualiza a entrada do modelo
            input_ids = prompt_ids + generated_ids

        return self._llm.decode(generated_ids)
    def _reset_decoder(self) -> None:
        """
        Reinicia o estado interno do decoder antes de uma nova geração.
        """

        self._state = STATE_START

        self._parameter_index = 0

        self._current_parameter = None

        self._expected_tokens = []

        self._expected_index = 0
    def _update_state(
        self,
        token: int,
        selected_function: FunctionDefinition,
    ) -> None:
        """
        Atualiza o estado da FSM após a geração de um token.
        """

        # Ainda estamos escrevendo uma sequência?
        if self._expected_tokens:

            self._expected_index += 1

            if self._expected_index < len(self._expected_tokens):
                return

            # Sequência terminou
            self._expected_tokens = []
            self._expected_index = 0

        if self._state == STATE_START:
            self._state = STATE_OPEN_OBJECT
            return

        if self._state == STATE_OPEN_OBJECT:
            self._state = STATE_KEY
            return

        if self._state == STATE_KEY:
            self._state = STATE_COLON
            return

        if self._state == STATE_COLON:
            self._state = STATE_VALUE
            return

        if self._state == STATE_VALUE:

            self._parameter_index += 1

            total = len(selected_function.parameters)

            if self._parameter_index >= total:
                self._state = STATE_END
            else:
                self._state = STATE_COMMA_OR_END

            return

        if self._state == STATE_COMMA_OR_END:
            self._state = STATE_KEY

    def _get_valid_tokens(
        self,
        selected_function: FunctionDefinition,
    ) -> list[int]:
        """
        Retorna os tokens permitidos no estado atual.
        """

        # Ainda existe uma sequência sendo escrita?
        if self._expected_tokens:
            return [
                self._expected_tokens[
                    self._expected_index
                ]
            ]

        if self._state == STATE_START:
            return [
                self._json_tokens["open_object"]
            ]

        if self._state == STATE_OPEN_OBJECT:

            parameters = list(
                selected_function.parameters.keys()
            )

            if not parameters:
                return [
                    self._json_tokens["close_object"]
                ]

            self._current_parameter = parameters[
                self._parameter_index
            ]

            self._expected_tokens = list(
                self._llm.encode(
                    f'"{self._current_parameter}"'
                )
            )

            return [
                self._expected_tokens[0]
            ]

        if self._state == STATE_KEY:
            return [
                self._json_tokens["colon"]
            ]

        if self._state == STATE_COLON:

            parameter = list(
                selected_function.parameters.values()
            )[self._parameter_index]

            if parameter.type == "number":
                return self._generate_number_tokens()

            if parameter.type == "string":
                return self._generate_string_tokens()

            if parameter.type == "boolean":
                return self._generate_boolean_tokens()

        if self._state == STATE_VALUE:

            total = len(selected_function.parameters)

            if self._parameter_index < total:
                return [
                    self._json_tokens["comma"]
                ]

            return [
                self._json_tokens["close_object"]
            ]

        if self._state == STATE_COMMA_OR_END:

            parameters = list(
                selected_function.parameters.keys()
            )

            self._current_parameter = parameters[
                self._parameter_index
            ]

            self._expected_tokens = list(
                self._llm.encode(
                    f'"{self._current_parameter}"'
                )
            )

            return [
                self._expected_tokens[0]
            ]

        return []

    def _select_next_token(
        self,
        logits: list[float],
        valid_tokens: list[int],
    ) -> int:
        """
        Escolhe o token de maior probabilidade entre os tokens válidos.
        """
        import numpy as np

        masked = np.full(
            len(logits),
            -np.inf,
        )

        for token in valid_tokens:
            masked[token] = logits[token]

        return int(np.argmax(masked))