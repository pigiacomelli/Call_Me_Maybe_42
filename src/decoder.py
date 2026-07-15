import json
import numpy as np
from src.llm import LLM
from src.models import FunctionDefinition

STATE_START = "STATE_START"
STATE_OPEN_OBJECT = "STATE_OPEN_OBJECT"
STATE_KEY = "STATE_KEY"
STATE_VALUE = "STATE_VALUE"
STATE_COMMA_OR_END = "STATE_COMMA_OR_END"
STATE_END = "STATE_END"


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
            "quote": self._llm.encode('"')[0],
        }

        self._state = STATE_START
        self._current_parameter = None
        self._parameter_index = 0
        self._expected_tokens = []
        self._expected_index = 0
        self._current_value_decoder = None

    def decode(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
    ) -> dict:
        """
        Gera os parâmetros da função utilizando constrained decoding.
        """
        # Reinicia o estado do decoder
        self._reset_decoder()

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

    def _build_prompt(
        self,
        prompt: str,
        selected_function: FunctionDefinition,
    ) -> str:
        """
        Retorna o prompt base para o modelo.
        """
        return prompt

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
            valid_tokens = self._get_valid_tokens(selected_function)

            # Escolhe o melhor token permitido
            next_token = self._select_next_token(logits, valid_tokens)

            # Adiciona o token gerado
            generated_ids.append(next_token)

            # Atualiza o estado da FSM
            self._update_state(next_token, selected_function)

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
        self._current_value_decoder = None

    def _update_state(
        self,
        token: int,
        selected_function: FunctionDefinition,
    ) -> None:
        """
        Atualiza o estado da FSM após a geração de um token.
        """
        # Ainda estamos escrevendo uma sequência (ex: string de chave)?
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
            parameters = list(selected_function.parameters.keys())
            if not parameters:
                self._state = STATE_END
                return
            self._state = STATE_KEY
            return

        if self._state == STATE_KEY:
            self._state = STATE_VALUE
            
            # Inicializa o decodificador do valor
            parameters = list(selected_function.parameters.values())
            parameter = parameters[self._parameter_index]
            
            # Delega a criação para a fábrica
            from src.value_decoders.factory import get_decoder
            
            self._current_value_decoder = get_decoder(parameter.type, self._llm)
            self._current_value_decoder.reset()
            return

        if self._state == STATE_VALUE:
            if self._current_value_decoder:
                self._current_value_decoder.consume(token)
                
                # Se o decodificador finalizou o valor
                if self._current_value_decoder.finished():
                    self._parameter_index += 1
                    self._state = STATE_COMMA_OR_END
            return

        if self._state == STATE_COMMA_OR_END:
            total = len(selected_function.parameters)
            if self._parameter_index < total:
                self._state = STATE_KEY
            else:
                self._state = STATE_END
            return

    def _get_valid_tokens(
        self,
        selected_function: FunctionDefinition,
    ) -> list[int]:
        """
        Retorna os tokens permitidos no estado atual.
        """
        # Ainda existe uma sequência sendo escrita?
        if self._expected_tokens:
            return [self._expected_tokens[self._expected_index]]

        if self._state == STATE_START:
            return [self._json_tokens["open_object"]]

        if self._state == STATE_OPEN_OBJECT:
            parameters = list(selected_function.parameters.keys())
            if not parameters:
                return [self._json_tokens["close_object"]]

            self._current_parameter = parameters[self._parameter_index]
            self._expected_tokens = list(
                self._llm.encode(f'"{self._current_parameter}"')
            )
            return [self._expected_tokens[0]]

        if self._state == STATE_KEY:
            return [self._json_tokens["colon"]]

        if self._state == STATE_VALUE:
            if self._current_value_decoder:
                return self._current_value_decoder.valid_tokens()
            return []

        if self._state == STATE_COMMA_OR_END:
            total = len(selected_function.parameters)
            if self._parameter_index < total:
                return [self._json_tokens["comma"]]
            return [self._json_tokens["close_object"]]

        return []

    def _select_next_token(
        self,
        logits: list[float],
        valid_tokens: list[int],
    ) -> int:
        """
        Escolhe o token de maior probabilidade entre os tokens válidos.
        """
        masked = np.full(len(logits), -np.inf)

        for token in valid_tokens:
            masked[token] = logits[token]

        return int(np.argmax(masked))