/* ====================================================================
   Copyright 2024-2026 Marc Tolkmitt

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

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows;

namespace MatrixFFN.Tools
{
    /// <summary>
    /// Shortcut for 'MessageBox'.
    /// No instance no fuss.
    /// </summary>
    public class Message
    {
        /// <summary>
        /// last edit: 18.12.26
        /// </summary>
        public Version version = new("0.3.0");
        /// <summary>
        /// Shows a 'MessageBox' for convenience.
        /// </summary>
        /// <param name="text"></param>
        /// <param name="owner">the window that is locked while the message is open ( 17.12.26 )</param>
        public static void Show( string text, Window? owner = null )
        {
            if ( owner != null )
                MessageBox.Show( owner, text,
                "Message", MessageBoxButton.OK, MessageBoxImage.Error );
            else
                MessageBox.Show( text,
                "Message", MessageBoxButton.OK, MessageBoxImage.Error );

        }   // end: Show

    }   // end: public class Message

}   // end: namespace MatrixFFN.Tools

