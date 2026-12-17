/* ====================================================================
   Copyright 2026 Marc Tolkmitt

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
==================================================================== */

// Ignore Spelling: FFN ILGPU

using ILGPU;
using ILGPU.Runtime;
using MatrixFFN.Tools;
using System;
using System.Reflection;
using System.Threading.Tasks;
using System.Windows;

namespace MatrixFFN
{
    /// <summary>
    /// interaction logic for MainWindow.xaml ( demo program, template 'EmptyWPFwithScroll' )
    /// </summary>
    public partial class MainWindow : Window
    {
        /// <summary>
        /// created on: 01.12.26
        /// last edit: 17.12.26
        /// </summary>
        Version version = new( "0.3.0" );
        /// <summary>
        /// the example: dataset and network
        /// </summary>
        readonly ParableDemo demo = new( );
        /// <summary>
        /// the big network window, created on the first use
        /// </summary>
        FFN_Window? networkWindow;
        /// <summary>
        /// the same window with 'FFN_ILGPU', created on the first use
        /// </summary>
        FFN_ILGPU_Window? networkWindowILGPU;

        /// <summary>
        /// standard constructor
        /// </summary>
        public MainWindow( )
        {
            InitializeComponent( );
            Height = Math.Min( Height, SystemParameters.WorkArea.Height );

            Assembly assembly = GetType( ).Assembly;
            string? package = assembly
                .GetCustomAttribute<AssemblyInformationalVersionAttribute>( )?.InformationalVersion;
            Display( "Init ... ok" );
            Display( $"{assembly.GetName( ).Name} {version}, App {App.version}, "
                + $"ParableDemo {ParableDemo.version}, package {package}" );

        }   // end: public MainWindow

        /// <summary>
        /// handler function -> Window_Closing
        /// </summary>
        /// <param name="sender">triggering UI-element</param>
        /// <param name="e">send parameter from it</param>
        private void Window_Closing( object sender, System.ComponentModel.CancelEventArgs e )
        {
            if ( networkWindow != null )
            {   // otherwise it would only hide
                networkWindow.isNowToEnd = true;
                networkWindow.Close( );
                networkWindow = null;

            }   // end: otherwise it would only hide
            if ( networkWindowILGPU != null )
            {   // otherwise it would only hide
                networkWindowILGPU.isNowToEnd = true;
                networkWindowILGPU.Close( );
                networkWindowILGPU = null;

            }   // end: otherwise it would only hide

        }   // end: private void Window_Closing

        /// <summary>
        /// handler function -> MenuItem
        /// used for exit routines
        /// </summary>
        /// <param name="sender">triggering UI-element</param>
        /// <param name="e">send parameter from it</param>
        private void MenuQuit_Click( object sender, RoutedEventArgs e )
        {
            this.Close( );

        }   // end: MenuQuit_Click

        /// <summary>
        /// handler function -> MenuItem: shows the dataset
        /// </summary>
        /// <param name="sender">triggering UI-element</param>
        /// <param name="e">send parameter from it</param>
        private void MenuShowData_Click( object sender, RoutedEventArgs e )
        {
            Display( "input:" );
            Display( ArrayToString( demo.Inputs ) );
            Display( "output:" );
            Display( ArrayToString( demo.Outputs ) );

        }   // end: MenuShowData_Click

        /// <summary>
        /// handler function -> MenuItem: lists the devices ILGPU can use
        /// </summary>
        /// <param name="sender">triggering UI-element</param>
        /// <param name="e">send parameter from it</param>
        private async void MenuDevices_Click( object sender, RoutedEventArgs e )
        {
            await RunAction( "ILGPU devices", ( ) =>
            {
                string text = "";
                using Context context = Context.CreateDefault( );
                foreach ( Device device in context )
                    text += device + ( DeviceChoice_ILGPU.HasFloat64( device ) ? "" : "   ( no 'double', not used )" ) + "\n";
                var gpus = DeviceChoice_ILGPU.GpusWithFloat64( context );
                for ( int pos = 0; pos < gpus.Count; pos++ )
                    text += $"gpuNumber {pos}: {gpus[ pos ].Name}\n";
                return ( text );

            } );

        }   // end: MenuDevices_Click

        /// <summary>
        /// handler function -> MenuItem: chooses the ILGPU device ( 'Tag' = 'DeviceKind' ).
        /// Only before the FFN_ILGPU window opens, all ILGPU objects share one device.
        /// </summary>
        /// <param name="sender">triggering UI-element</param>
        /// <param name="e">send parameter from it</param>
        private void MenuDevice_Click( object sender, RoutedEventArgs e )
        {
            DeviceKind kind = ( DeviceKind )int.Parse( ( string )( ( FrameworkElement )sender ).Tag );
            try
            {
                MatrixILGPU.deviceChoice = new DeviceChoice_ILGPU( kind );
                Display( $"ILGPU device choice: {kind}, used when the FFN_ILGPU window opens" );

            }
            catch ( InvalidOperationException ex )
            {
                Display( $"Error: {ex.Message}" );

            }
            menuDeviceAuto.IsChecked = ( MatrixILGPU.deviceChoice.kind == DeviceKind.Auto );
            menuDeviceGPU.IsChecked = ( MatrixILGPU.deviceChoice.kind == DeviceKind.GPU );
            menuDeviceCPU.IsChecked = ( MatrixILGPU.deviceChoice.kind == DeviceKind.CPU );

        }   // end: MenuDevice_Click

        /// <summary>
        /// handler function -> MenuItem: new network
        /// </summary>
        /// <param name="sender">triggering UI-element</param>
        /// <param name="e">send parameter from it</param>
        private async void MenuInit_Click( object sender, RoutedEventArgs e )
        {
            await RunAction( "initialize the 'FFN'", demo.InitNetwork );

        }   // end: MenuInit_Click

        /// <summary>
        /// handler function -> MenuItem: trains, the 'Tag' has the epochs
        /// </summary>
        /// <param name="sender">triggering UI-element</param>
        /// <param name="e">send parameter from it</param>
        private async void MenuTrain_Click( object sender, RoutedEventArgs e )
        {
            long epochs = long.Parse( ( string )( ( FrameworkElement )sender ).Tag );
            await RunAction( $"calling 'Fit' for {epochs} epochs of the dataset...",
                ( ) => demo.Train( epochs ) + PredictText( ) );

        }   // end: MenuTrain_Click

        /// <summary>
        /// handler function -> MenuItem: predicts the dataset
        /// </summary>
        /// <param name="sender">triggering UI-element</param>
        /// <param name="e">send parameter from it</param>
        private async void MenuPredict_Click( object sender, RoutedEventArgs e )
        {
            await RunAction( "collecting the results of prediction...", PredictText );

        }   // end: MenuPredict_Click

        /// <summary>
        /// handler function -> MenuItem: loads a network
        /// </summary>
        /// <param name="sender">triggering UI-element</param>
        /// <param name="e">send parameter from it</param>
        private async void MenuLoad_Click( object sender, RoutedEventArgs e )
        {
            var dialog = new Microsoft.Win32.OpenFileDialog
            {
                DefaultExt = ".network",
                Filter = "network save file (.network)|*.network"
            };
            if ( dialog.ShowDialog( this ) == true )
                await RunAction( $"loading {dialog.FileName}", ( ) => demo.Load( dialog.FileName ) );

        }   // end: MenuLoad_Click

        /// <summary>
        /// handler function -> MenuItem: saves the network
        /// </summary>
        /// <param name="sender">triggering UI-element</param>
        /// <param name="e">send parameter from it</param>
        private async void MenuSave_Click( object sender, RoutedEventArgs e )
        {
            var dialog = new Microsoft.Win32.SaveFileDialog
            {
                FileName = "FFN",
                DefaultExt = ".network",
                Filter = "network save file (.network)|*.network"
            };
            if ( dialog.ShowDialog( this ) == true )
                await RunAction( $"saving {dialog.FileName}", ( ) =>
                {
                    demo.Save( dialog.FileName );
                    return ( "saved" );

                } );

        }   // end: MenuSave_Click

        /// <summary>
        /// handler function -> MenuItem: opens the network window ( it has its own network )
        /// </summary>
        /// <param name="sender">triggering UI-element</param>
        /// <param name="e">send parameter from it</param>
        private void MenuWindow_Click( object sender, RoutedEventArgs e )
        {
            try
            {
                networkWindow ??= new FFN_Window { Owner = this };
                networkWindow.Show( );
                networkWindow.Activate( );

            }
            catch ( Exception ex )
            {
                Display( $"Error: {ex.Message}" );

            }

        }   // end: MenuWindow_Click

        /// <summary>
        /// handler function -> MenuItem: opens the network window with 'FFN_ILGPU'
        /// </summary>
        /// <param name="sender">triggering UI-element</param>
        /// <param name="e">send parameter from it</param>
        private void MenuWindowILGPU_Click( object sender, RoutedEventArgs e )
        {
            try
            {
                networkWindowILGPU ??= new FFN_ILGPU_Window { Owner = this };
                networkWindowILGPU.Show( );
                networkWindowILGPU.Activate( );
                if ( menuDevice.IsEnabled )
                {   // the device is in use now, it can not change any more
                    menuDevice.IsEnabled = false;
                    menuDevice.Header = $"ILGPU device: {MatrixILGPU.deviceName}";
                    Display( $"ILGPU device: {MatrixILGPU.deviceName}" );

                }   // end: the device is in use now, it can not change any more

            }
            catch ( Exception ex )
            {
                Display( $"Error: {ex.Message}" );

            }

        }   // end: MenuWindowILGPU_Click


        // ---------------------------------------------     helper functions

        /// <summary>
        /// Runs one action in a worker thread. The only place where the errors are shown.
        /// Meanwhile the menus working on the network are locked.
        /// </summary>
        /// <param name="title">first line of the output</param>
        /// <param name="action">the work, delivers the text to show</param>
        async Task RunAction( string title, Func<string> action )
        {
            Display( title );
            menuData.IsEnabled = false;
            menuFFN.IsEnabled = false;
            try
            {
                Display( await Task.Run( action ) );

            }
            catch ( Exception ex )
            {
                Display( $"Error: {ex.Message}" );

            }
            finally
            {
                menuData.IsEnabled = true;
                menuFFN.IsEnabled = true;

            }

        }   // end: RunAction

        /// <summary>
        /// helper function, prediction of the dataset as text
        /// </summary>
        /// <returns>one line per pattern</returns>
        string PredictText( )
        {
            return ( "[ input; wanted; predicted ]\n" + ArrayToString( demo.Predict( ), true ) );

        }   // end: PredictText

        /// <summary>
        /// helper function, writing array data into a string
        /// </summary>
        /// <param name="data">2d ragged array </param>
        /// <param name="textWrap">true: one line per row</param>
        /// <returns>the data as string</returns>
        public string ArrayToString( double[][] data, bool textWrap = false )
        {
            string text = "";

            foreach ( double[] dat in data )
            {
                text += $" [ {string.Join( "; ", dat )} ] ";
                if ( textWrap )
                    text += "\n";

            }
            text += "\n";
            return ( text );

        }   // end: ArrayToString

        /// <summary>
        /// helper function to write the text into the main window
        /// </summary>
        /// <param name="text">input string</param>
        public void Display( string? text )
        {
            if ( !Dispatcher.CheckAccess( ) )
            {   // called from a worker thread
                Dispatcher.BeginInvoke( ( ) => Display( text ) );
                return;
            }   // end: called from a worker thread
            if ( !string.IsNullOrEmpty( text ) )
                textBlock.Text += text + "\n";
            textScroll.ScrollToBottom( );

        }   // end: Display

    }   // end: class MainWindow

}   // end: namespace MatrixFFN
