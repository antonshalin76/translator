package com.translator.audio;

import android.app.Activity;
import android.os.CancellationSignal;

import androidx.credentials.ClearCredentialStateRequest;
import androidx.credentials.CredentialManager;
import androidx.credentials.CredentialManagerCallback;
import androidx.credentials.CustomCredential;
import androidx.credentials.GetCredentialRequest;
import androidx.credentials.GetCredentialResponse;
import androidx.credentials.exceptions.ClearCredentialException;
import androidx.credentials.exceptions.GetCredentialCancellationException;
import androidx.credentials.exceptions.GetCredentialException;

import com.google.android.libraries.identity.googleid.GetSignInWithGoogleOption;
import com.google.android.libraries.identity.googleid.GoogleIdTokenCredential;

import java.util.function.BooleanSupplier;

import okhttp3.Call;

final class GoogleLogin {
    interface Result {
        void complete(String session, int error);
    }

    private final Activity activity;
    private final BrokerClient broker;
    private final BooleanSupplier visible;
    private final Result result;
    private final CancellationSignal picker = new CancellationSignal();
    private Call request;

    GoogleLogin(Activity activity, BrokerClient broker, BooleanSupplier visible, Result result) {
        this.activity = activity;
        this.broker = broker;
        this.visible = visible;
        this.result = result;
    }

    void start(boolean switchingAccount) {
        if (switchingAccount) {
            clearCredentialState(activity, picker, this::requestChallenge);
        } else {
            requestChallenge();
        }
    }

    static void clearCredentialState(Activity activity, CancellationSignal cancellation, Runnable finished) {
        CredentialManager.create(activity).clearCredentialStateAsync(new ClearCredentialStateRequest(),
                cancellation, activity::runOnUiThread, new CredentialManagerCallback<Void, ClearCredentialException>() {
                    @Override
                    public void onResult(Void result) {
                        finished.run();
                    }

                    @Override
                    public void onError(ClearCredentialException error) {
                        finished.run();
                    }
                });
    }

    private void requestChallenge() {
        if (picker.isCanceled()) {
            return;
        }
        request = broker.challenge((call, status, nonce) -> {
            if (picker.isCanceled()) {
                return;
            }
            if (!visible.getAsBoolean()) {
                result.complete(null, 0);
            } else if (status != 200) {
                result.complete(null, status == 429 ? R.string.error_broker_quota : R.string.error_broker);
            } else {
                chooseAccount(nonce);
            }
        });
    }

    void cancel() {
        picker.cancel();
        if (request != null) {
            request.cancel();
        }
    }

    private void chooseAccount(String nonce) {
        var option = new GetSignInWithGoogleOption.Builder(BuildConfig.GOOGLE_WEB_CLIENT_ID)
                .setNonce(nonce).build();
        var credentials = new GetCredentialRequest.Builder().addCredentialOption(option).build();
        CredentialManager.create(activity).getCredentialAsync(activity, credentials, picker,
                activity::runOnUiThread, new CredentialManagerCallback<GetCredentialResponse, GetCredentialException>() {
                    @Override
                    public void onResult(GetCredentialResponse response) {
                        if (picker.isCanceled()) {
                            return;
                        }
                        if (!(response.getCredential() instanceof CustomCredential account)
                                || !account.getType().equals(GoogleIdTokenCredential.TYPE_GOOGLE_ID_TOKEN_CREDENTIAL)) {
                            result.complete(null, R.string.error_google_login);
                            return;
                        }
                        try {
                            sendIdentity(GoogleIdTokenCredential.createFrom(account.getData()).getIdToken());
                        } catch (IllegalArgumentException e) {
                            result.complete(null, R.string.error_google_login);
                        }
                    }

                    @Override
                    public void onError(GetCredentialException error) {
                        if (!picker.isCanceled()) {
                            result.complete(null, error instanceof GetCredentialCancellationException
                                    ? 0 : R.string.error_google_login);
                        }
                    }
                });
    }

    private void sendIdentity(String idToken) {
        request = broker.signIn(idToken, (call, status, session) -> {
            if (picker.isCanceled()) {
                if (session != null) {
                    broker.signOut(session);
                }
            } else {
                int message = switch (status) {
                    case 200 -> 0;
                    case 401 -> R.string.error_google_login;
                    case 403 -> R.string.error_google_account;
                    case 429 -> R.string.error_broker_quota;
                    default -> R.string.error_broker;
                };
                result.complete(session, message);
            }
        });
    }
}
